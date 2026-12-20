export const PROP_ICON_SIZES = [
  16,
  32,
  64,
  128
];

export const PROP_CATEGORIES = {
  "vehicle": {
    "label": "Vehicle",
    "view": "three_quarter",
    "size_dim": "length",
    "size_m": 4.2,
    "long_axis": "z",
    "tris": 2000,
    "tri_hint": "Vehicles: 1,500–3,000 tris (tank ~2,500, car ~1,500)",
    "tag": "vehicle focus"
  },
  "weapon": {
    "label": "Weapon / Handheld",
    "view": "side",
    "size_dim": "length",
    "size_m": 1.0,
    "long_axis": "z",
    "tris": 800,
    "tri_hint": "Handheld items: 300–1,200 tris",
    "tag": "weapon focus"
  },
  "item": {
    "label": "Item",
    "view": "three_quarter",
    "size_dim": "height",
    "size_m": 0.3,
    "long_axis": "x",
    "tris": 600,
    "tri_hint": "Items: 200–1,000 tris"
  },
  "pickup": {
    "label": "Pickup / Collectible",
    "view": "top_three_quarter",
    "size_dim": "width",
    "size_m": 0.3,
    "long_axis": "x",
    "tris": 300,
    "tri_hint": "Pickups: 100–600 tris (coin ~150)"
  },
  "furniture": {
    "label": "Furniture / Environment",
    "view": "three_quarter",
    "size_dim": "width",
    "size_m": 0.8,
    "long_axis": "x",
    "tris": 500,
    "tri_hint": "Environment props: 200–800 tris (crate ~300)"
  },
  "other": {
    "label": "Other",
    "view": "three_quarter",
    "size_dim": "height",
    "size_m": 1.0,
    "long_axis": "x",
    "tris": 1500,
    "tri_hint": "Props: 300–3,000 tris"
  }
};

export const PROP_VIEWS = {
  "three_quarter": {
    "label": "3/4 view",
    "tags": "three-quarter view"
  },
  "side": {
    "label": "Side view",
    "tags": "from side, side view"
  },
  "top_three_quarter": {
    "label": "3/4 from above",
    "tags": "three-quarter view, from above"
  },
  "front": {
    "label": "Front view",
    "tags": "front view"
  }
};

export const PROP_SIZE_PRESETS = [
  {
    "id": "tank",
    "label": "Tank · 6.5 m long",
    "category": "vehicle",
    "size_dim": "length",
    "size_m": 6.5
  },
  {
    "id": "car",
    "label": "Car · 4.2 m long",
    "category": "vehicle",
    "size_dim": "length",
    "size_m": 4.2
  },
  {
    "id": "sword",
    "label": "Sword · 1.0 m long",
    "category": "weapon",
    "size_dim": "length",
    "size_m": 1.0
  },
  {
    "id": "chest",
    "label": "Chest · 0.8 m wide",
    "category": "furniture",
    "size_dim": "width",
    "size_m": 0.8
  },
  {
    "id": "crate",
    "label": "Crate · 1.0 m",
    "category": "furniture",
    "size_dim": "width",
    "size_m": 1.0
  },
  {
    "id": "coin",
    "label": "Coin · 0.05 m",
    "category": "pickup",
    "size_dim": "width",
    "size_m": 0.05
  }
];
