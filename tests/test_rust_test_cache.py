"""Persistent Rust cache identity, exclusive leases and owned-process cleanup, without compiling Rust."""
import _thread
import contextlib
import ctypes
import io
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_rust_tests as runner


def _lock_holder(path, ready):
    with runner.cache_lock(Path(path), 3):
        ready.set()
        os._exit(9)


def _run_probe(root, cache, script, tag):
    with contextlib.redirect_stdout(io.StringIO()):
        code = runner.run_cached([sys.executable, str(script)], Path(root),
            {**os.environ, 'PROBE_TAG':tag}, Path(cache), {'compiler':'fixture'})
    raise SystemExit(code)


class RustTestCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='rust_cache_check_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root/'cache'
        self.cache.mkdir()
        self.ctx = multiprocessing.get_context('spawn')

    def test_workspace_and_task_target_changes_reuse_identity(self):
        base = {'RUSTFLAGS':'flags'}
        a = runner.identity_for(self.root, {**base,'POLYSPRITE_ROOT':'checkout-a','TEMP':'tmp-a','CARGO_TARGET_DIR':'target-a'},
                                'rustc version','cargo version')
        b = runner.identity_for(self.root, {**base,'POLYSPRITE_ROOT':'checkout-b','TEMP':'tmp-b','CARGO_TARGET_DIR':'target-b'},
                                'rustc version','cargo version')
        self.assertEqual(runner.cache_key(a), runner.cache_key(b))
        self.assertNotIn('TEMP',a['environment'])

    def test_toolchain_flags_and_profiles_partition_the_cache(self):
        base = runner.identity_for(self.root, {'RUSTFLAGS':'one'}, 'rustc-a', 'cargo-a', {'abi':'a'})
        variants = [runner.identity_for(self.root, {'RUSTFLAGS':'two'}, 'rustc-a','cargo-a',{'abi':'a'}),
                    runner.identity_for(self.root, {'RUSTFLAGS':'one'}, 'rustc-b','cargo-a',{'abi':'a'}),
                    runner.identity_for(self.root, {'RUSTFLAGS':'one'}, 'rustc-a','cargo-b',{'abi':'a'}),
                    runner.identity_for(self.root, {'RUSTFLAGS':'one'}, 'rustc-a','cargo-a',{'abi':'b'}),
                    runner.identity_for(self.root, {'RUSTFLAGS':'one','CARGO_PROFILE_RELEASE_OPT_LEVEL':'1'},
                                        'rustc-a','cargo-a',{'abi':'a'})]
        self.assertTrue(all(runner.cache_key(v)!=runner.cache_key(base) for v in variants))
        self.assertEqual(runner.cache_key({'a':1,'b':2}),runner.cache_key({'b':2,'a':1}))

    def test_link_only_paths_do_not_discard_compiled_rust_dependencies(self):
        a = runner.identity_for(self.root, {'POLYSPRITE_SKINTOKENS_BUILD_DIR':'artifact-a', 'VULKAN_SDK':'sdk-a'},
                                'rustc', 'cargo', {'abi':'same'})
        b = runner.identity_for(self.root, {'POLYSPRITE_SKINTOKENS_BUILD_DIR':'artifact-b', 'VULKAN_SDK':'sdk-b'},
                                'rustc', 'cargo', {'abi':'same'})
        self.assertEqual(runner.cache_key(a), runner.cache_key(b))

    def test_cache_lives_in_work_folder_or_outside_checkouts(self):
        main = self.root/'main'
        worktree = main/'.work/worktrees/task'
        worktree.mkdir(parents=True)
        self.assertEqual(runner.cache_location(worktree,main,{},[main,worktree]),main/'.work/cache/rust-test')
        outside = self.root/'outside'
        self.assertEqual(runner.cache_location(worktree,main,{'POLYSPRITE_RUST_TEST_CACHE_ROOT':str(outside)}),outside)
        for invalid in (main/'target',main/'.work/tmp/cache',worktree/'target'):
            with self.assertRaises(ValueError):
                runner.cache_location(worktree,main,{'POLYSPRITE_RUST_TEST_CACHE_ROOT':str(invalid)})
        other = self.root/'elsewhere/other'
        with self.assertRaises(ValueError):
            runner.cache_location(worktree,main,{'POLYSPRITE_RUST_TEST_CACHE_ROOT':str(other/'cache')},[other])

    def test_native_paths_prefer_explicit_and_local_artifacts_and_reject_stale_fallback(self):
        main=self.root/'main'
        task=self.root/'task'
        relative=Path('native-build')
        for checkout in (main,task):
            source=checkout/'src-tauri/crates/gpu/src/bridge.cpp'
            source.parent.mkdir(parents=True)
            source.write_text('native source')
        self.assertEqual(runner.native_directory(task,main,{},'BUILD_DIR',relative,'native.lib'),str(main/relative))
        (task/'src-tauri/crates/gpu/src/bridge.cpp').write_text('changed native source')
        with self.assertRaises(ValueError):
            runner.native_directory(task,main,{},'BUILD_DIR',relative,'native.lib')
        (task/relative).mkdir()
        (task/relative/'native.lib').write_bytes(b'fixture')
        self.assertEqual(runner.native_directory(task,main,{},'BUILD_DIR',relative,'native.lib'),str(task/relative))
        self.assertEqual(runner.native_directory(task,main,{'BUILD_DIR':'explicit'},'BUILD_DIR',relative,'native.lib'),str(task/'explicit'))

    def test_failed_and_successful_commands_both_run_even_when_cache_exists(self):
        script = self.root/'count.py'
        script.write_text("import os; from pathlib import Path; p=Path(os.environ['CARGO_TARGET_DIR']); p.mkdir(parents=True,exist_ok=True); assert str(p)==os.environ['CARGO_BUILD_BUILD_DIR']; n=p/'counter'; n.write_text(str(int(n.read_text())+1 if n.exists() else 1))")
        identity = {'toolchain':'fixture'}
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(2):
                self.assertEqual(runner.run_cached([sys.executable,str(script)],self.root,dict(os.environ),self.cache,identity),0)
            self.assertEqual(runner.run_cached([sys.executable,'-c','raise SystemExit(3)'],self.root,dict(os.environ),self.cache,identity),3)
        bucket = self.cache/runner.cache_key(identity)
        self.assertEqual((bucket/'target/counter').read_text(),'2')
        self.assertEqual(json.loads((bucket/'last-run.json').read_text())['exit_code'],3)
        self.assertTrue((bucket/'cache.lock').exists())

    def test_two_build_and_test_invocations_cannot_overlap(self):
        script = self.root/'probe.py'
        script.write_text("""import json,os,time
from pathlib import Path
p=Path(os.environ['CARGO_TARGET_DIR']); p.mkdir(parents=True,exist_ok=True)
started=time.monotonic()
time.sleep(0.3)
(p/(os.environ['PROBE_TAG']+'.json')).write_text(json.dumps({'start':started,'end':time.monotonic()}))
""")
        processes = [self.ctx.Process(target=_run_probe,args=(self.root,self.cache,script,tag)) for tag in ('a','b')]
        try:
            for p in processes: p.start()
            for p in processes:
                p.join(10)
                self.assertEqual(p.exitcode,0)
        finally:
            for p in processes:
                if p.is_alive(): p.terminate()
                p.join(5)
        folder=self.cache/runner.cache_key({'compiler':'fixture'})/'target'
        rows=sorted((json.loads((folder/(tag+'.json')).read_text()) for tag in ('a','b')),key=lambda x:x['start'])
        self.assertLessEqual(rows[0]['end'],rows[1]['start'])

    def test_process_death_releases_lock_without_deleting_the_lock_file(self):
        path=self.cache/'crash.lock'
        ready=self.ctx.Event()
        process=self.ctx.Process(target=_lock_holder,args=(str(path),ready))
        try:
            process.start()
            self.assertTrue(ready.wait(5))
            process.join(5)
            self.assertEqual(process.exitcode,9)
            with runner.cache_lock(path,1):
                self.assertTrue(path.exists())
        finally:
            if process.is_alive(): process.terminate()
            process.join(5)

    def test_wait_timeout_does_not_steal_a_live_lock(self):
        path=self.cache/'busy.lock'
        with runner.cache_lock(path):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(TimeoutError):
                with runner.cache_lock(path,0.1):
                    self.fail('A second owner entered the cache')
        with runner.cache_lock(path,1): pass

    def test_interruption_stops_owned_processes_before_releasing_cache(self):
        marker=self.root/'child.pid'
        stop=threading.Event()
        def interrupt_ready():
            deadline=time.monotonic()+10
            while not marker.exists() and time.monotonic()<deadline and not stop.wait(0.02): pass
            if not stop.is_set(): _thread.interrupt_main()
        thread=threading.Thread(target=interrupt_ready)
        thread.start()
        identity={'compiler':'interrupt'}
        command=[sys.executable,'-c',"import os,time; from pathlib import Path; Path(os.environ['CACHE_TEST_PID']).write_text(str(os.getpid())); time.sleep(60)"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code=runner.run_cached(command,self.root,{**os.environ,'CACHE_TEST_PID':str(marker)},self.cache,identity)
        finally:
            stop.set()
            thread.join(2)
        self.assertEqual(code,130)
        self.assertTrue(marker.exists())
        with runner.cache_lock(self.cache/runner.cache_key(identity)/'cache.lock',1): pass
        if os.name=='nt':
            api=ctypes.WinDLL('kernel32',use_last_error=True)
            api.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong]
            api.OpenProcess.restype=ctypes.c_void_p
            api.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
            api.CloseHandle.argtypes=[ctypes.c_void_p]
            handle=api.OpenProcess(0x100000,False,int(marker.read_text()))
            if handle:
                try: self.assertEqual(api.WaitForSingleObject(handle,0),0,'Interrupted Cargo child survived')
                finally: api.CloseHandle(handle)

    def test_unit_gate_keeps_kernel_suites_and_routes_filtered_rust_through_cache(self):
        text=(Path(runner.ROOT)/'scripts/run_tests.py').read_text()
        self.assertIn('"pytest", "tests/kernel"',text)
        self.assertIn('"scripts/run_rust_tests.py", args.k',text)
        self.assertNotIn('cargo test --release',text)

    def test_gate_runs_library_and_integration_tests_but_never_sd_ffi(self):
        command=runner.test_command()
        self.assertEqual(command[:2],['cargo','test'])
        self.assertIn('--workspace',command)
        self.assertIn('--lib',command)
        self.assertEqual(command[command.index('--test')+1],'*')
        self.assertEqual(command[command.index('--')+1:],['--skip','sd_ffi'])
        self.assertEqual(runner.test_command('bake')[-1],'bake')
        scoped=runner.test_command('',['polysprite-kernels','polysprite'])
        self.assertNotIn('--workspace',scoped)
        self.assertEqual(scoped[scoped.index('-p'):scoped.index('-p')+4],['-p','polysprite-kernels','-p','polysprite'])
        self.assertIn('--lib',scoped)
        crates=Path(runner.ROOT)/'src-tauri/crates'
        self.assertTrue(list(crates.glob('*/tests/*.rs')),'integration tests exist and must be in the gate')

    def test_integration_tests_are_asked_for_only_where_a_package_has_them(self):
        # Cargo refuses `--test '*'` ("no test target matches pattern") when no package in scope has a tests/
        # folder, which made `-p polysprite-gpu` and `-p polysprite` run nothing.
        def manifest(folder, name):
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'Cargo.toml').write_text(f'[package]\nname = "{name}"\n', encoding='utf-8')
        manifest(self.root/'src-tauri', 'app')
        (self.root/'src-tauri/Cargo.toml').write_text('[workspace]\nmembers = []\n[package]\nname = "app"\n',
                                                      encoding='utf-8')
        manifest(self.root/'src-tauri/crates/plain', 'plain')
        manifest(self.root/'src-tauri/crates/tested', 'tested')
        (self.root/'src-tauri/crates/tested/tests').mkdir()
        (self.root/'src-tauri/crates/tested/tests/it.rs').write_text('', encoding='utf-8')
        has_tests=lambda c: c[c.index('--lib')+1:c.index('--lib')+3]==['--test','*']
        for packages, expected in (((), True), (('plain',), False), (('app',), False), (('app', 'plain'), False),
                                   (('plain', 'tested'), True), (('tested',), True)):
            command=runner.test_command('', packages, root=self.root)
            self.assertEqual(has_tests(command), expected, packages)
            self.assertEqual(command[-3:], ['--', '--skip', 'sd_ffi'])
        # The real workspace: the crates with tests/ keep them, the GPU crate and the app get only --lib.
        real=runner.package_dirs()
        self.assertTrue({'polysprite', 'polysprite-gpu', 'polysprite-kernels', 'polysprite-studio-kernel'} <= set(real))
        self.assertTrue(has_tests(runner.test_command('', ['polysprite-kernels'])))
        self.assertTrue(has_tests(runner.test_command('', ['polysprite-studio-kernel'])))
        self.assertFalse(has_tests(runner.test_command('', ['polysprite-gpu'])))
        self.assertFalse(has_tests(runner.test_command('', ['polysprite'])))

    def test_sources_another_checkout_built_differently_are_touched_so_cargo_rebuilds_them(self):
        # Every checkout shares one bucket and Cargo trusts mtimes, so an old file that differs from the
        # last build (made by any checkout) would be skipped; touching it makes Cargo recompile it.
        import subprocess
        checkout=self.root/'checkout'; crate=checkout/'src-tauri/crates/g'
        crate.mkdir(parents=True)
        subprocess.run(['git','init','-q',str(checkout)],check=True)
        (crate/'build.rs').write_text('fn main() { println!("cargo:rustc-link-lib=static=llama"); }')
        (crate/'lib.rs').write_text('pub fn same() {}')
        bucket=self.cache/'bucket'; bucket.mkdir()
        other={**runner.source_hashes(checkout),'src-tauri/crates/g/build.rs':'built-by-main'}
        (bucket/'sources.json').write_text(json.dumps(other))
        old=time.time()-86400
        for name in ('build.rs','lib.rs'): os.utime(crate/name,(old,old))
        runner.refresh_changed_sources(checkout,bucket)
        self.assertGreater((crate/'build.rs').stat().st_mtime,old+60)
        self.assertEqual((crate/'lib.rs').stat().st_mtime,old)
        self.assertEqual(json.loads((bucket/'sources.json').read_text()),runner.source_hashes(checkout))
        os.utime(crate/'build.rs',(old,old))
        runner.refresh_changed_sources(checkout,bucket)
        self.assertEqual((crate/'build.rs').stat().st_mtime,old)


if __name__=='__main__':
    unittest.main()
