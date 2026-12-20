"""Plugin screen declarations and gallery persistence on the native host."""

import json

import pytest

from regressions import ExpectedRegression
from test_plugin_authoring import Client
from test_plugin_ctx_gpu import request

LITE = "/api/lite"
PLUGINS = f"{LITE}/plugins"
SCRIPT = """
const look = {
  type: "object", additionalProperties: false,
  properties: {
    outfit: {type: "string", default: "default", title: "Character", "x-pictures": "outfits"},
    size: {type: "integer", enum: [32, 64], default: 32, title: "Size"},
    tilt: {type: "number", minimum: 0, maximum: 60, default: 10, "x-ends": ["Level", "Above"]},
  },
};
definePlugin({
  actions: {
    "sheets.make": {
      title: "Make a card.", http: "POST /make", effect: "project", undo: "snapshot", args: look,
      run(ctx, req) {
        const pixels = new Uint8Array(req.size * req.size * 8);
        for (let i = 0; i < pixels.length; i += 4) pixels.set([200, 40, 40, 255], i);
        const png = ctx.kernels.image_encode_rgba_nd({
          tensor: ctx.nd("uint8", [req.size, req.size * 2, 4], pixels),
        }).blob;
        return {result: ctx.results("cards").add(png, {label: "Card", settings: req})};
      },
    },
    "sheets.list": {
      title: "List cards", http: "GET /list", effect: "read",
      run(ctx) { return ctx.results("cards").list(); },
    },
    "sheets.wrong": {
      title: "Undeclared strip", http: "POST /wrong", effect: "read",
      run(ctx) { return ctx.results("nope").list(); },
    },
  },
  screens: {
    sheets: {
      label: "Sheets", results: {name: "cards", tile: 150},
      cards: [{id: "sheets.look", card: "Look", fields: look, mainAction: "sheets.make", mainLabel: "Make"}],
    },
  },
});
"""


def package(script=SCRIPT, *, manifest=""):
    return ("sheets", script, {"manifest": manifest})


def screen(studio, ident="sheets"):
    manifest = request(studio, "GET", f"{LITE}/ui/manifest")
    assert manifest["api"] == "1.0"
    return next((item for item in manifest["screens"] if item["id"] == ident), None)


def project_doc(studio):
    name = request(studio, "GET", f"{LITE}/state")["project"]["path"]
    return json.loads((studio.projects_dir / name / "project.json").read_text(encoding="utf-8"))


def records(studio):
    return project_doc(studio)["data"]["results"]["sheets/cards"]


def make(studio, size=32):
    return request(studio, "POST", "/api/plugins/sheets/make", {
        "outfit": "default", "size": size, "tilt": 5,
    })["result"]


def test_the_built_in_screens_are_in_the_manifest_in_tab_order(studio):
    manifest = request(studio, "GET", f"{LITE}/ui/manifest")
    assert manifest["api"] == "1.0"
    screens = manifest["screens"]
    assert [item["id"] for item in screens if item.get("primary")] == ["concept", "sprites", "3d"]
    expected_owners = {
        "concept": "plugin:concept",
        "sprites": "plugin:sprite",
        "3d": "plugin:lowpoly",
    }
    for ident, owner in expected_owners.items():
        item = next(item for item in screens if item["id"] == ident)
        assert item["kinds"] == ["character", "prop"] and item["owner"] == owner
        assert item["layout"] == "workbench" and item["view"] == "script"
        (workbench,) = [page for page in manifest["pages"] if page.get("screen") == ident and page["slot"] == "screen.workbench"]
        assert workbench["owner"] == owner


def test_results_are_kept_listed_served_deleted_and_restored(plugin_host):
    studio = plugin_host(package())
    first, second = make(studio), make(studio, 64)
    ids = [first["id"], second["id"]]
    for result in (first, second):
        assert result["url"] == f"{LITE}/results/sheets/cards/{result['id']}/image", result
    assert (second["settings"], second["width"], second["height"]) == (
        {"outfit": "default", "size": 64, "tilt": 5}, 128, 64,
    )
    route = f"{LITE}/results/sheets/cards/{ids[0]}"
    listed = "/api/plugins/sheets/list"
    assert [row["id"] for row in records(studio)] == ids
    assert [row["id"] for row in request(studio, "GET", listed)] == ids[::-1]
    assert request(studio, "GET", f"{LITE}/history")["can_undo"]
    code, _, png = studio.raw("GET", f"{route}/image?t=x")
    assert code == 200 and png[:8] == b"\x89PNG\r\n\x1a\n"
    code, headers, _ = studio.raw("GET", f"{route}/image?download=1")
    assert code == 200 and "attachment" in dict(headers).get("content-disposition", "")
    token = request(studio, "DELETE", route)["undo"]
    assert token and [row["id"] for row in request(studio, "GET", listed)] == ids[1:]
    assert studio.raw("GET", f"{route}/image")[0] == 404
    restore = {"key": "sheets/cards", "token": token}
    assert request(studio, "POST", f"{LITE}/results/restore", restore)["restored"] == ids[0]
    assert [row["id"] for row in records(studio)] == ids
    assert [row["id"] for row in request(studio, "GET", listed)] == ids[::-1]
    assert studio.raw("GET", f"{route}/image")[0] == 200
    assert request(studio, "POST", f"{LITE}/results/restore", restore, status=404)["code"] == "not_found"
    assert studio.raw("DELETE", f"{LITE}/results/sheets/cards/nope")[0] == 404
    assert studio.raw("GET", f"{LITE}/results/Bad%20Key/x/y/image")[0] in (400, 404)
    code, _, error = studio.json("POST", "/api/plugins/sheets/wrong", {})
    assert code >= 400 and "nope" in error["detail"], error


def test_a_plugin_turned_off_keeps_its_results_and_gets_them_back(plugin_host):
    studio = plugin_host(package())
    result = make(studio)
    assert request(studio, "POST", f"{PLUGINS}/disable", {"name": "sheets"})["state"] == "off"
    assert screen(studio) is None
    assert studio.json("POST", "/api/plugins/sheets/make", {})[0] == 404
    assert [row["id"] for row in records(studio)] == [result["id"]]
    assert studio.raw("GET", result["url"])[0] == 200
    request(studio, "POST", f"{PLUGINS}/enable", {"name": "sheets"})
    assert screen(studio) is not None
    assert [row["id"] for row in request(studio, "GET", "/api/plugins/sheets/list")] == [result["id"]]


def test_plugin_results_reopen_with_their_project(plugin_host):
    studio = plugin_host(package())
    result = make(studio)
    state = request(studio, "GET", f"{LITE}/state")["project"]
    original = studio.raw("GET", result["url"])
    assert original[0] == 200 and original[2].startswith(b"\x89PNG")
    request(studio, "POST", f"{LITE}/projects/create", {"kind": "character", "title": "Other"})
    assert studio.raw("GET", result["url"])[0] == 404
    request(studio, "POST", f"{LITE}/projects/open", {"path": state["path"]})
    assert request(studio, "GET", f"{LITE}/state")["project"]["path"] == state["path"]
    assert [row["id"] for row in request(studio, "GET", "/api/plugins/sheets/list")] == [result["id"]]
    after = studio.raw("GET", result["url"])
    assert after[0] == 200 and after[2] == original[2]


@pytest.mark.xfail(strict=True, raises=ExpectedRegression, reason="Manifest accepts unregistered project kinds")
def test_plugin_kinds_set_its_screens_and_actions(plugin_host):
    invalid = ("badkinds", "definePlugin({});", {"manifest": 'kinds = ["vehicle"]\n'})
    studio = plugin_host(package(manifest='kinds = ["prop"]\n'), invalid, enabled=False, project="prop")
    request(studio, "POST", f"{PLUGINS}/enable", {"name": "sheets"})
    assert screen(studio)["kinds"] == ["prop"]
    listing = Client(studio)
    assert listing.info("sheets")["kinds"] == ["prop"]
    assert request(studio, "GET", f"{LITE}/tools/sheets_make")["kinds"] == ["prop"]
    assert make(studio)["id"]
    bad = listing.info("badkinds")
    if bad["state"] == "off" and bad["kinds"] == ["vehicle"]:
        raise ExpectedRegression("Manifest kinds admits a kind registered by no plugin.")
    assert bad["state"] == "broken" and "kinds" in bad["problem"], bad


@pytest.mark.parametrize(("declaration", "diagnostic"), [
    ('screens: {"two words": {label: "Mine"}}', "one lowercase word"),
    ('screens: {concept: {label: "Mine"}}', "declared twice"),
    ('screens: {extra: {cards: [{id: "extra.card", fields: "object"}]}}', "fields"),
    ('screens: {extra: {cards: [{id: "extra.card", needs: ["banana"]}]}}', "undeclared artifact"),
    ('steps: {probe: {card: "A", produces: ["nobody"]}}', "undeclared"),
    ('screens: {extra: {cards: [{id: "extra.card", mainAction: "nobody.go"}]}}', "nobody declared"),
])
def test_screen_declarations_are_checked(plugin_host, declaration, diagnostic):
    studio = plugin_host(package(f"definePlugin({{{declaration}}});"), enabled=False)
    result = request(studio, "POST", f"{PLUGINS}/enable", {"name": "sheets"}, status=400)
    assert diagnostic in result["detail"], result
    assert not Client(studio).info("sheets")["loaded"]
