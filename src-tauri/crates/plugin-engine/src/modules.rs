//! A plugin is the ES modules in its own files. Imports resolve only to those files, by relative
//! path, never above the plugin folder. Every module is compiled to bytecode in a throwaway context
//! that has the compiler; the plugin's context has no compiler (no `eval`, no `Function` from
//! strings) and loads only that bytecode.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use rquickjs::loader::{ImportAttributes, Loader, Resolver};
use rquickjs::module::{Declared, WriteOptions};
use rquickjs::{Ctx, Exception, Module};

/// Module name of the prelude. `:` can't appear in a plugin file name, so no import reaches it.
pub(crate) const PRELUDE: &str = "polysprite:prelude";

/// Compiled modules by name: bytecode, or the compile error raised when the module is imported.
pub(crate) type Compiled = Rc<RefCell<HashMap<String, Result<Vec<u8>, String>>>>;

/// A file name as the plugin's files give it: `/` separators, relative, no `.` or `..` parts.
pub(crate) fn clean_name(name: &str) -> Result<String, String> {
    let name = name.replace('\\', "/");
    if name.starts_with('/') || name.contains(':') || name.contains('\0') {
        return Err(format!("\"{name}\" is not a file name inside the plugin."));
    }
    let mut parts = Vec::new();
    for part in name.split('/') {
        match part {
            "" | "." => {}
            ".." => return Err(format!("\"{name}\" is not a file name inside the plugin.")),
            p => parts.push(p),
        }
    }
    if parts.is_empty() {
        return Err("A plugin file has an empty name.".into());
    }
    Ok(parts.join("/"))
}

/// The file an import names, relative to the importing module. Only `./` and `../` imports exist.
pub(crate) fn resolve_import(base: &str, spec: &str) -> Result<String, String> {
    if !(spec.starts_with("./") || spec.starts_with("../")) {
        return Err(format!(
            "Plugins import only their own files, by relative path (\"./{spec}\"), not \"{spec}\"."
        ));
    }
    if spec.contains('\\') || spec.contains(':') || spec.contains('\0') {
        return Err(format!("\"{spec}\" is not a file name inside the plugin."));
    }
    let mut parts: Vec<&str> = match base.rfind('/') {
        Some(i) => base[..i].split('/').filter(|p| !p.is_empty()).collect(),
        None => Vec::new(),
    };
    for part in spec.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(format!("\"{spec}\" (from {base}) points outside the plugin folder."));
                }
            }
            p => parts.push(p),
        }
    }
    Ok(parts.join("/"))
}

pub(crate) fn is_module(name: &str) -> bool {
    name.ends_with(".js") || name.ends_with(".mjs")
}

/// Compiles one module in `ctx` (a context with the compiler) to bytecode.
pub(crate) fn compile(ctx: &Ctx<'_>, name: &str, source: &str) -> Result<Vec<u8>, String> {
    let module = match Module::declare(ctx.clone(), name, source) {
        Ok(m) => m,
        Err(rquickjs::Error::Exception) => return Err(exception_text(ctx, ctx.catch()).0),
        Err(e) => return Err(format!("{name}: {e}")),
    };
    module
        .write(WriteOptions::default())
        .map_err(|e| format!("{name}: {e}"))
}

/// Message and stack of a thrown value, for errors raised outside the prelude's own reporting.
pub(crate) fn exception_text(_ctx: &Ctx<'_>, value: rquickjs::Value<'_>) -> (String, Option<String>) {
    if let Some(obj) = value.as_object() {
        if let Some(exc) = Exception::from_object(obj.clone()) {
            let name: Option<String> = obj.get("name").ok();
            let message = exc.message().unwrap_or_default();
            let text = match name {
                Some(n) if !n.is_empty() => format!("{n}: {message}"),
                _ => message,
            };
            let stack = exc.stack().filter(|s| !s.is_empty());
            // A syntax error's location is only in its stack: keep it in the message too.
            let text = match (&stack, text.starts_with("SyntaxError")) {
                (Some(s), true) => format!("{text}\n{}", s.trim_end()),
                _ => text,
            };
            return (text, stack);
        }
    }
    let text = value
        .as_string()
        .and_then(|s| s.to_string().ok())
        .unwrap_or_else(|| format!("{value:?}"));
    (text, None)
}

pub(crate) struct FileResolver {
    pub names: Rc<Vec<String>>,
}

impl Resolver for FileResolver {
    fn resolve<'js>(
        &mut self,
        ctx: &Ctx<'js>,
        base: &str,
        name: &str,
        _attributes: Option<ImportAttributes<'js>>,
    ) -> rquickjs::Result<String> {
        let found = resolve_import(base, name).and_then(|path| {
            if self.names.iter().any(|n| *n == path) {
                Ok(path)
            } else {
                Err(format!("The plugin has no file \"{path}\" (imported from {base})."))
            }
        });
        found.map_err(|msg| Exception::throw_reference(ctx, &msg))
    }
}

/// Loads modules in both phases. While compiling (in the context with the compiler) it compiles
/// the imported file from source and keeps its bytecode, since QuickJS-NG resolves a module's
/// imports as it compiles it. Afterwards it only loads bytecode.
pub(crate) struct BytecodeLoader {
    pub sources: Rc<HashMap<String, String>>,
    pub compiled: Compiled,
    pub compiling: Rc<Cell<bool>>,
}

impl Loader for BytecodeLoader {
    fn load<'js>(
        &mut self,
        ctx: &Ctx<'js>,
        name: &str,
        _attributes: Option<ImportAttributes<'js>>,
    ) -> rquickjs::Result<Module<'js, Declared>> {
        if self.compiling.get() {
            let Some(source) = self.sources.get(name).filter(|_| is_module(name)) else {
                return Err(not_a_module(ctx, name));
            };
            let module = Module::declare(ctx.clone(), name, source.as_str())?;
            let bytes = module.write(WriteOptions::default())?;
            self.compiled.borrow_mut().insert(name.to_string(), Ok(bytes));
            return Ok(module);
        }
        match self.compiled.borrow().get(name) {
            // SAFETY: the bytecode was written by this loader or `compile`, in this runtime, from
            // the plugin's source.
            Some(Ok(bytes)) => unsafe { Module::load(ctx.clone(), bytes) },
            Some(Err(msg)) => Err(Exception::throw_syntax(ctx, msg)),
            None => Err(not_a_module(ctx, name)),
        }
    }
}

fn not_a_module(ctx: &Ctx<'_>, name: &str) -> rquickjs::Error {
    Exception::throw_type(ctx, &format!("\"{name}\" is not a JavaScript module (.js or .mjs)."))
}
