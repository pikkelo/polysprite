# Polysprite UX Bar (read before any UI work)

Polysprite is used by game artists and indie developers, not by the people who built it. They want a finished
model. They shouldn't need to understand the pipeline, the engine or how a tool is implemented to use it.

"It works and the tests pass" is not done. **Done means a first-time user can do the task without reading
anything**, and the screen still looks like it was designed as a whole.

## Principles

1. **Explanatory text means the design isn't working.** If a control needs a sentence to explain how to use it, change
   the control instead: show a preview, let the user drag in the view, regroup, or rename. Hints may name
   shortcuts and gestures; they don't explain the layout.
2. **Organise by the user's task, not the implementation.** Group controls by what the person is trying to do,
   and put each setting next to the thing it affects. No drawers full of parameters.
3. **Show it, don't ask for numbers.** Angles, positions, sizes and colors are picked in the view or on a
   preview, with live feedback. Number fields are optional, for precision.
4. **Every control has a sensible home.** Actions used all the time (Undo, Redo, Apply, Discard, Stop) live in one
   place that stays put, the same in every tool, and are never pushed off screen. A new panel or floating box has
   to justify why it can't live in an existing one. A control that acts on one item sits on that item.
5. **The same pattern everywhere.** Gestures, selection, apply/cancel and undo work the same way in every
   tool. If edits are pending, there's a visible Apply.
6. **State is visible and reversible.** Show what is selected, pending and applied, with form (a meter, an orange
   button, a dashed outline) rather than words. A selection can always be cleared (click it again, click empty
   space, Esc). Every edit can be undone. Deleting acts at once with Undo, not a confirm question.
7. **The layout doesn't move under the user.** The view keeps its size when tools change, and nothing jumps,
   including controls beside a status that changes. Don't stop a jump by fixing a height and leaving empty space.
8. **Start simple.** Defaults should work and must not silently alter what the user generated. Advanced options
   stay out of sight until needed. Start from the general case and don't bake in one kind of model (parts are
   loose pieces first; roles such as wheels and turrets are an option).
9. **Words: short and plain.** No engine or model names, licence tags, timings, tooltips that repeat the
   label, or "!". Use the same word everywhere ("color", not "colour").
10. **Look:** nine-slice pixel frames, no rounded corners, and the studio components in `app/ui/`. Keep the
    existing hierarchy: a lighter top bar, state-colored step numbers, bright text for actions and values, dimmer
    text for labels. Don't restyle it in a mockup.
11. **Show each fact once (no state echoing or boilerplate headers).** Any piece of state (tool/mode name, active
    item, pass/try counter, pending status) may appear **at most once** in the visible view. If a control already
    shows it (e.g. `◀ 2 / 2 ▶`, an active rail button, a modal title, an orange Apply button), never repeat it in a
    header, subtitle, or badge. Do not add an uppercase kicker + status subtitle to a drawer or sub-panel when its
    parent modal, tab, or rail button already names the context, and never put narration sentences (`"Paint a mask,
    then generate"`, `"Uncheck to…"`) inside panels or under checkboxes—use short labels and hover tooltips.

## How to work

- **Plan structural changes first**: a new tool, panel or flow, or moving where controls live. Propose it as an
  interactive mockup at 1366×768 with a Now / Proposed switch and real states (a job running, pending edits, a
  selection), and discuss it in an issue before implementation.
- **Review before calling it done.** Run the app on a sandbox port (never 7865) with sandbox data folders and
  screenshot every changed screen at 1366×768, empty and in use. For each, ask: would a person look here for
  this? Does it explain itself without words? Does it fit the rest of the screen?
- **For bigger changes, get a fresh reviewer.** Share the screenshots and a user goal with a reviewer.
  Ask where they would hesitate or expect a control elsewhere.
- **Keep `guide:ux` in step.** The in-app agent can't read this file: `plugins/studio/docs/cards.md` (`## ux`)
  condenses it for plugin authors. Change both together.
- **Fix the structure; don't cover it with text.** If the real fix is out of scope, add an entry to
  `docs/UX_ISSUES.md`. Don't record individual bugs or screen layouts here: this file holds principles, and a
  new line belongs only if it's a principle not already covered.
