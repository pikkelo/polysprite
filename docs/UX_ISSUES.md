# Known UX issues

Record the affected control, the behavior an artist sees, and the intended interaction. Remove resolved entries.

## Viewport and editing

- During animation the dotted Mirror X seam follows bind-pose triangles. Mirrored edits resolve correctly, but the guide should follow the skinned surface.
- At 960×600, the lower 3D tool buttons require scrolling within their rail.
- Adding a texture view gives no preview of the extra surface it covers before paint runs. Each camera frames the entire model, even for a small patch.
- The pending-changes list jumps to a tool. Artists cannot remove an earlier stroke independently of later edits. Undo after Apply restores the previous outfit as a single state.
- Grab › Part selects loose pieces. Selecting a fused door or chimney independently requires cutting it first. Hinge axes and motion ranges are adjusted under More and could be placed directly on the model.
- A low-poly rebuild can restore a loose piece deleted by Grab › Part. The removed region should survive re-decimation.
- At 1366×768 the weight-fix status and recovery choices can be separated by scrolling or the More menu.

## Workflow controls

- The Concept identity form exposes the underlying subject tag vocabulary. Use plain choices an artist recognizes.
- A prop can receive vehicle-specific part names and motions before the artist assigns a role. New parts should start neutral.
- A step with multiple methods uses a generic Method list. Show the available choices in the context of the step.
- The Inpaint panel shows Base prompt and Strength. Ask only what to change.
- With a dozen groups of one kind in Sprites, the list pushes Base and the card under it out of sight at 1366x768. They should stay in reach.
- The From picker in Sprites cuts long outfit names ("Outfit w…"), so outfits that look alike can't be told apart there. The whole name should be readable.
- Redo Upper Body in the Animate card changes nothing on a rig whose joints don't have humanoid names, as every joint counts as legs. It should be off there.
- With the Palette panel open in Sprites or Concept, the checkerboard ends behind the panel, short of the tool rail.
- The Concept tag on an outfit card, the LIVE PREVIEW badge and a picked cut in the Knife list use blue and pale yellow that nothing else on the screen uses. They should take the theme's colors.

## Palettes and projects

- In Sprites and on T-Pose and View pictures, a tone added or removed by hand in the Palette panel can't be undone until a picture is made from it. Concept has a step for each. Every edit should be undoable.
- At 1366×768 the 3D Paint options row runs past the viewport edge (the last control after More is clipped). Opening a side drawer can also clip the 3D view and options toolbars. Keep every control reachable as the viewport narrows.
- Size & Shading material names describe low-saturation colors by hue alone (palette_tuner.rs `ramp_name`): a character’s skin shows as "Yellow", "Green" and "Grey-green" rows. Name neutral and low-chroma materials by lightness and warmth (cream, beige, brown, grey) when the perceptual mapper replaces the tuner's materials.
- Pixel size and color count use lists. A preview would let artists compare the choices on the image.
- The project folder depth limit includes the length of the projects root and reserves space for generated files. A long root can leave little room for organization.

## Agents (MCP)

- Two Polysprite instances can run on the same data folder: a headless one started by `polysprite.exe --mcp --start-engine` and the window the user opens later on another port. Nothing stops this, so an agent's edits land in the headless instance and never appear in the window. A lock on the data folder, or the window attaching to the running instance, would prevent it.
