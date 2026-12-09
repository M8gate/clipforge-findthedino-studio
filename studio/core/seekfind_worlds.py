"""210+ distinct, ultra-dense vertical 'Where's Waldo' seek-and-find worlds across 14 architectural render engines.

Each archetype renders a genuinely different spatial layout, lighting mood, architectural framing,
prop-style silhouette set, and subtle green/teal decoy accents so Tiny Dino blends in naturally.
"""
from __future__ import annotations

import math
import random
import sys
from typing import Any, Callable

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)

CANON_W, CANON_H = 1620, 2880

WORLD_CATEGORIES: list[str] = [
    "Featured",
    "Shops & Boutiques",
    "Street Markets",
    "Wild Nature",
    "Beaches & Coasts",
    "Arcades & Tech",
    "Food & Bakeries",
    "Castles & Libraries",
    "Cities & Skylines",
    "Festivals & Fairs",
    "Space & Cosmos",
    "Cozy Rooms",
    "Aquariums & Zoos",
    "Sports & Arenas",
    "Gardens & Farms",
]


def _w(
    wid: str,
    name: str,
    category: str,
    archetype: str,
    bg_top: str,
    bg_bot: str,
    surface: str,
    accent: str,
    palette: list[str],
    mood: str,
    prop_style: str,
) -> dict[str, Any]:
    return {
        "id": wid,
        "name": name,
        "category": category,
        "archetype": archetype,
        "bg_top": bg_top,
        "bg_bot": bg_bot,
        "surface": surface,
        "accent": accent,
        "palette": list(palette),
        "mood": mood,
        "prop_style": prop_style,
    }


# ------------------------------------------------------------------ 210 Curated Worlds (15 per archetype x 14 categories)
WORLD_SPECS: list[dict[str, Any]] = [
    # ================================================================ 1. Shops & Boutiques (shelf_shop)
    _w("tokyo_snack_shop", "Tokyo Ramen & Snack Shop", "Shops & Boutiques", "shelf_shop",
       "#2B1C19", "#1B110E", "#8B5A3C", "#F59E0B",
       ["#EF4444", "#F59E0B", "#22C55E", "#38BDF8", "#EC4899", "#84CC16", "#FDE047"], "upbeat", "snacks"),
    _w("retro_vinyl_store", "Midnight Vinyl Record Store", "Shops & Boutiques", "shelf_shop",
       "#1C192E", "#100E1B", "#6B4423", "#F43F5E",
       ["#F43F5E", "#A855F7", "#14B8A6", "#FACC15", "#3B82F6", "#4ADE80", "#FB923C"], "lofi", "vinyl"),
    _w("apothecary_bottles", "Old Town Apothecary Bottles", "Shops & Boutiques", "shelf_shop",
       "#1F1A14", "#120F0B", "#78492A", "#10B981",
       ["#10B981", "#34D399", "#A855F7", "#F59E0B", "#38BDF8", "#F43F5E", "#84CC16"], "tense", "bottles"),
    _w("succulent_nursery", "Sunny Ceramic Plant Boutique", "Shops & Boutiques", "shelf_shop",
       "#F5EFE6", "#E5D8C5", "#B07D56", "#16A34A",
       ["#22C55E", "#16A34A", "#84CC16", "#EA580C", "#F59E0B", "#0EA5E9", "#F472B6"], "lofi", "plants"),
    _w("comic_collectibles", "Super Comic & Figure Vault", "Shops & Boutiques", "shelf_shop",
       "#1E293B", "#0F172A", "#475569", "#FACC15",
       ["#EF4444", "#3B82F6", "#FACC15", "#22C55E", "#A855F7", "#14B8A6", "#FB7185"], "upbeat", "comics"),
    _w("kyoto_pottery_kiln", "Kyoto Handmade Pottery Shop", "Shops & Boutiques", "shelf_shop",
       "#2E241E", "#1D1612", "#8C6244", "#14B8A6",
       ["#14B8A6", "#D97706", "#3B82F6", "#84CC16", "#E11D48", "#F59E0B", "#6EE7B7"], "lofi", "pottery"),
    _w("hype_sneaker_wall", "Downtown Hype Sneaker Wall", "Shops & Boutiques", "shelf_shop",
       "#18181B", "#09090B", "#3F3F46", "#22D3EE",
       ["#EF4444", "#22D3EE", "#4ADE80", "#FACC15", "#EC4899", "#F97316", "#10B981"], "upbeat", "sneakers"),
    _w("kawaii_plush_mart", "Harajuku Pastel Plushie Mart", "Shops & Boutiques", "shelf_shop",
       "#FDF2F8", "#FCE7F3", "#F9A8D4", "#EC4899",
       ["#F472B6", "#6EE7B7", "#A78BFA", "#FDE047", "#38BDF8", "#86EFAC", "#FB7185"], "funny", "plushies"),
    _w("vintage_music_shop", "Bohemian Ukulele & Drum Shop", "Shops & Boutiques", "shelf_shop",
       "#332016", "#1E120C", "#9A5B32", "#F59E0B",
       ["#D97706", "#DC2626", "#16A34A", "#2563EB", "#FACC15", "#14B8A6", "#EC4899"], "lofi", "instruments"),
    _w("curiosity_antiques", "London Curiosity Antique Shop", "Shops & Boutiques", "shelf_shop",
       "#261E19", "#15100D", "#6E4B32", "#D97706",
       ["#D97706", "#15803D", "#991B1B", "#0D9488", "#CA8A04", "#7C3AED", "#65A30D"], "tense", "antiques"),
    _w("matcha_tea_emporium", "Uji Matcha & Tea Tin Emporium", "Shops & Boutiques", "shelf_shop",
       "#1E2B22", "#121B15", "#7C5836", "#4ADE80",
       ["#4ADE80", "#22C55E", "#F59E0B", "#F43F5E", "#14B8A6", "#FDE047", "#A855F7"], "lofi", "bottles"),
    _w("retro_soda_fountain", "1950s Craft Soda Bottle Wall", "Shops & Boutiques", "shelf_shop",
       "#ECFEFF", "#CFFAFE", "#FB7185", "#06B6D4",
       ["#EF4444", "#06B6D4", "#22C55E", "#F59E0B", "#EC4899", "#84CC16", "#8B5CF6"], "upbeat", "bottles"),
    _w("boardgame_cafe_wall", "Cozy Board Game Vault", "Shops & Boutiques", "shelf_shop",
       "#2C1F1A", "#1C130F", "#875738", "#F97316",
       ["#F97316", "#3B82F6", "#22C55E", "#EF4444", "#A855F7", "#14B8A6", "#FACC15"], "funny", "comics"),
    _w("seoul_convenience", "Seoul 24-Hour Convenience Aisle", "Shops & Boutiques", "shelf_shop",
       "#EFF6FF", "#DBEAFE", "#3B82F6", "#EC4899",
       ["#EC4899", "#3B82F6", "#22C55E", "#F59E0B", "#A855F7", "#14B8A6", "#EF4444"], "upbeat", "snacks"),
    _w("miniature_dollhouse", "Swiss Miniature Toy Workshop", "Shops & Boutiques", "shelf_shop",
       "#FEF3C7", "#FDE68A", "#B45309", "#DC2626",
       ["#DC2626", "#16A34A", "#2563EB", "#F59E0B", "#EC4899", "#84CC16", "#0D9488"], "funny", "plushies"),

    # ================================================================ 2. Street Markets (market_aisle)
    _w("kyoto_night_market", "Kyoto Glowing Night Market", "Street Markets", "market_aisle",
       "#0D1029", "#1B173D", "#5E3722", "#F59E0B",
       ["#EF4444", "#F59E0B", "#4ADE80", "#38BDF8", "#EC4899", "#14B8A6", "#FDE047"], "lofi", "lanterns"),
    _w("marrakech_spice_souk", "Marrakech Spice & Lantern Souk", "Street Markets", "market_aisle",
       "#431407", "#7C2D12", "#B45309", "#FACC15",
       ["#EA580C", "#FACC15", "#10B981", "#E11D48", "#3B82F6", "#84CC16", "#F59E0B"], "upbeat", "spices"),
    _w("amsterdam_flower_row", "Amsterdam Floating Flower Market", "Street Markets", "market_aisle",
       "#BAE6FD", "#E0F2FE", "#785337", "#EC4899",
       ["#EC4899", "#FACC15", "#22C55E", "#A855F7", "#F97316", "#16A34A", "#38BDF8"], "upbeat", "flowers"),
    _w("taipei_boba_alley", "Taipei Shilin Food Alley", "Street Markets", "market_aisle",
       "#13112B", "#261B47", "#6B3F28", "#FB7185",
       ["#FB7185", "#FACC15", "#4ADE80", "#38BDF8", "#C084FC", "#2DD4BF", "#FB923C"], "upbeat", "lanterns"),
    _w("barcelona_boqueria", "Barcelona Fruit & Juice Stalls", "Street Markets", "market_aisle",
       "#FEF3C7", "#FDE68A", "#92400E", "#EF4444",
       ["#EF4444", "#F97316", "#22C55E", "#FACC15", "#A855F7", "#84CC16", "#EC4899"], "upbeat", "fruits"),
    _w("tsukiji_seafood_lane", "Tsukiji Morning Seafood Lane", "Street Markets", "market_aisle",
       "#0F2942", "#1E3A5F", "#475569", "#38BDF8",
       ["#38BDF8", "#FB7185", "#14B8A6", "#F59E0B", "#22C55E", "#E2E8F0", "#F97316"], "upbeat", "seafood"),
    _w("jaipur_silk_bazaar", "Jaipur Pink City Silk Bazaar", "Street Markets", "market_aisle",
       "#831843", "#BE185D", "#9A3412", "#FDE047",
       ["#F43F5E", "#FDE047", "#10B981", "#38BDF8", "#A855F7", "#FB923C", "#4ADE80"], "upbeat", "fabrics"),
    _w("paris_flea_marche", "Paris Montmartre Flea Market", "Street Markets", "market_aisle",
       "#312E81", "#4C1D95", "#78350F", "#FBBF24",
       ["#F59E0B", "#EC4899", "#14B8A6", "#38BDF8", "#84CC16", "#EF4444", "#C084FC"], "lofi", "antiques"),
    _w("oaxaca_fiesta_market", "Oaxaca Folk Art & Mask Market", "Street Markets", "market_aisle",
       "#1E1B4B", "#431407", "#92400E", "#EC4899",
       ["#EC4899", "#22C55E", "#FACC15", "#3B82F6", "#F97316", "#14B8A6", "#EF4444"], "funny", "masks"),
    _w("bangkok_floating_row", "Bangkok Canal Produce Stalls", "Street Markets", "market_aisle",
       "#064E3B", "#0F766E", "#78350F", "#FACC15",
       ["#FACC15", "#22C55E", "#F97316", "#EC4899", "#38BDF8", "#84CC16", "#EF4444"], "upbeat", "fruits"),
    _w("istanbul_grand_bazaar", "Istanbul Mosaic Lantern Bazaar", "Street Markets", "market_aisle",
       "#1E1B4B", "#311B3D", "#854D0E", "#F59E0B",
       ["#F59E0B", "#EF4444", "#06B6D4", "#10B981", "#A855F7", "#4ADE80", "#EC4899"], "tense", "spices"),
    _w("seattle_pike_market", "Pike Place Flower & Fish Row", "Street Markets", "market_aisle",
       "#1E293B", "#334155", "#7C2D12", "#EF4444",
       ["#EF4444", "#38BDF8", "#22C55E", "#FACC15", "#F472B6", "#14B8A6", "#FB923C"], "upbeat", "seafood"),
    _w("venice_mask_alley", "Venice Carnival Mask Stalls", "Street Markets", "market_aisle",
       "#172554", "#1E1B4B", "#78350F", "#FBBF24",
       ["#FBBF24", "#E11D48", "#8B5CF6", "#10B981", "#38BDF8", "#4ADE80", "#F97316"], "tense", "masks"),
    _w("provence_herb_market", "Provence Lavender & Herb Stalls", "Street Markets", "market_aisle",
       "#EDE9FE", "#DDD6FE", "#92400E", "#8B5CF6",
       ["#8B5CF6", "#22C55E", "#F59E0B", "#EC4899", "#14B8A6", "#84CC16", "#38BDF8"], "lofi", "flowers"),
    _w("cairo_carpet_souk", "Cairo Woven Carpet Alley", "Street Markets", "market_aisle",
       "#451A03", "#78350F", "#92400E", "#F59E0B",
       ["#DC2626", "#F59E0B", "#0D9488", "#2563EB", "#65A30D", "#EC4899", "#FACC15"], "tense", "fabrics"),

    # ================================================================ 3. Wild Nature (nature_biome)
    _w("redwood_fern_grove", "Giant Redwood & Fern Grove", "Wild Nature", "nature_biome",
       "#0C4A6E", "#14532D", "#166534", "#4ADE80",
       ["#15803D", "#22C55E", "#4ADE80", "#84CC16", "#F59E0B", "#EF4444", "#0D9488"], "lofi", "forest"),
    _w("glowing_mushroom_wood", "Bioluminescent Mushroom Forest", "Wild Nature", "nature_biome",
       "#0B1026", "#14263D", "#1E293B", "#2DD4BF",
       ["#2DD4BF", "#A855F7", "#4ADE80", "#EC4899", "#38BDF8", "#FACC15", "#22C55E"], "lofi", "mushrooms"),
    _w("arashiyama_bamboo", "Arashiyama Emerald Bamboo Grove", "Wild Nature", "nature_biome",
       "#D9F99D", "#166534", "#14532D", "#84CC16",
       ["#22C55E", "#4ADE80", "#84CC16", "#15803D", "#F59E0B", "#EF4444", "#14B8A6"], "lofi", "bamboo"),
    _w("swiss_alpine_meadow", "Swiss Alps Wildflower Meadow", "Wild Nature", "nature_biome",
       "#38BDF8", "#BAE6FD", "#16A34A", "#FACC15",
       ["#22C55E", "#15803D", "#FACC15", "#EC4899", "#3B82F6", "#84CC16", "#F97316"], "upbeat", "alpine"),
    _w("sonoran_cactus_sunset", "Sonoran Saguaro Cactus Sunset", "Wild Nature", "nature_biome",
       "#F97316", "#FDE047", "#C2410C", "#22C55E",
       ["#16A34A", "#22C55E", "#84CC16", "#EF4444", "#F59E0B", "#EC4899", "#14B8A6"], "lofi", "desert"),
    _w("sakura_river_valley", "Kyoto Cherry Blossom Valley", "Wild Nature", "nature_biome",
       "#FCE7F3", "#FBCFE8", "#15803D", "#F472B6",
       ["#F472B6", "#FB7185", "#22C55E", "#4ADE80", "#FDE047", "#38BDF8", "#A855F7"], "lofi", "cherry_blossom"),
    _w("bayou_firefly_marsh", "Firefly Lily Pad Cypress Swamp", "Wild Nature", "nature_biome",
       "#0F172A", "#064E3B", "#065F46", "#84CC16",
       ["#22C55E", "#84CC16", "#14B8A6", "#FDE047", "#F472B6", "#4ADE80", "#38BDF8"], "tense", "swamp"),
    _w("sedona_red_canyon", "Sedona Red Rock Canyon Trail", "Wild Nature", "nature_biome",
       "#38BDF8", "#FDBA74", "#9A3412", "#EA580C",
       ["#EA580C", "#DC2626", "#22C55E", "#84CC16", "#FACC15", "#14B8A6", "#A855F7"], "upbeat", "canyon"),
    _w("iceland_aurora_ice", "Iceland Aurora Glacier Valley", "Wild Nature", "nature_biome",
       "#090E24", "#0E4A5C", "#1E3A5F", "#4ADE80",
       ["#38BDF8", "#4ADE80", "#2DD4BF", "#A855F7", "#F8FAFC", "#22C55E", "#FACC15"], "tense", "glacier"),
    _w("hawaii_volcano_ferns", "Hawaiian Lava & Jungle Ferns", "Wild Nature", "nature_biome",
       "#1C1917", "#450A0A", "#292524", "#F97316",
       ["#F97316", "#EF4444", "#FACC15", "#22C55E", "#4ADE80", "#84CC16", "#14B8A6"], "tense", "volcano"),
    _w("autumn_maple_ridge", "Vermont Golden Maple Forest", "Wild Nature", "nature_biome",
       "#7DD3FC", "#FEF3C7", "#9A3412", "#F97316",
       ["#F97316", "#EF4444", "#FACC15", "#16A34A", "#84CC16", "#A855F7", "#14B8A6"], "lofi", "forest"),
    _w("fairy_toadstool_ring", "Sunlit Fairy Toadstool Clearing", "Wild Nature", "nature_biome",
       "#A7F3D0", "#D9F99D", "#15803D", "#EF4444",
       ["#EF4444", "#22C55E", "#84CC16", "#FACC15", "#EC4899", "#38BDF8", "#4ADE80"], "funny", "mushrooms"),
    _w("amazon_canopy_mist", "Amazon Emerald Canopy Falls", "Wild Nature", "nature_biome",
       "#065F46", "#047857", "#064E3B", "#4ADE80",
       ["#16A34A", "#22C55E", "#4ADE80", "#14B8A6", "#F43F5E", "#FACC15", "#38BDF8"], "upbeat", "swamp"),
    _w("patagonia_granite", "Patagonia Peaks & Pine Ridge", "Wild Nature", "nature_biome",
       "#1D4ED8", "#93C5FD", "#1E3A2F", "#10B981",
       ["#10B981", "#22C55E", "#38BDF8", "#F59E0B", "#EC4899", "#84CC16", "#E2E8F0"], "tense", "alpine"),
    _w("mojave_joshua_dusk", "Mojave Neon Cactus Twilight", "Wild Nature", "nature_biome",
       "#4C1D95", "#F43F5E", "#7C2D12", "#4ADE80",
       ["#22C55E", "#4ADE80", "#EC4899", "#FACC15", "#FB923C", "#2DD4BF", "#A855F7"], "lofi", "desert"),

    # ================================================================ 4. Beaches & Coasts (beach_water)
    _w("coral_reef_lagoon", "Coral Reef Turquoise Lagoon", "Beaches & Coasts", "beach_water",
       "#0284C7", "#2DD4BF", "#FDE68A", "#F97316",
       ["#F97316", "#EC4899", "#22C55E", "#14B8A6", "#FACC15", "#3B82F6", "#4ADE80"], "upbeat", "lagoon"),
    _w("santa_monica_pier", "Santa Monica Boardwalk & Pier", "Beaches & Coasts", "beach_water",
       "#38BDF8", "#BAE6FD", "#D6A77A", "#EF4444",
       ["#EF4444", "#F59E0B", "#22C55E", "#3B82F6", "#EC4899", "#14B8A6", "#FACC15"], "upbeat", "pier"),
    _w("rocky_tidepool_cove", "Pacific Starfish Tidepool Cove", "Beaches & Coasts", "beach_water",
       "#0369A1", "#0D9488", "#78716C", "#FB7185",
       ["#FB7185", "#F97316", "#22C55E", "#14B8A6", "#A855F7", "#FACC15", "#4ADE80"], "lofi", "tidepool"),
    _w("amalfi_sailboat_bay", "Amalfi Sailboat Regatta Bay", "Beaches & Coasts", "beach_water",
       "#0284C7", "#0EA5E9", "#FCD34D", "#EF4444",
       ["#EF4444", "#FACC15", "#22C55E", "#EC4899", "#3B82F6", "#14B8A6", "#F97316"], "upbeat", "sailing"),
    _w("splash_waterpark", "Tropical Waterslide Splash Park", "Beaches & Coasts", "beach_water",
       "#38BDF8", "#06B6D4", "#FEF08A", "#EC4899",
       ["#EC4899", "#FACC15", "#4ADE80", "#F97316", "#A855F7", "#22D3EE", "#22C55E"], "funny", "waterpark"),
    _w("bora_bora_bungalows", "Bora Bora Overwater Bungalows", "Beaches & Coasts", "beach_water",
       "#0EA5E9", "#14B8A6", "#FDE68A", "#10B981",
       ["#10B981", "#22C55E", "#F472B6", "#FACC15", "#38BDF8", "#FB923C", "#2DD4BF"], "lofi", "lagoon"),
    _w("maine_lobster_harbor", "Maine Colorful Fishing Harbor", "Beaches & Coasts", "beach_water",
       "#1D4ED8", "#60A5FA", "#94A3B8", "#DC2626",
       ["#DC2626", "#F59E0B", "#16A34A", "#2563EB", "#14B8A6", "#FACC15", "#EC4899"], "upbeat", "harbor"),
    _w("waikiki_surf_lineup", "Waikiki Sunset Surfboard Beach", "Beaches & Coasts", "beach_water",
       "#FB7185", "#FDBA74", "#F59E0B", "#14B8A6",
       ["#14B8A6", "#22C55E", "#FACC15", "#EC4899", "#38BDF8", "#EF4444", "#84CC16"], "upbeat", "surf"),
    _w("bali_palm_cove", "Bali Palm Frond Secret Cove", "Beaches & Coasts", "beach_water",
       "#0284C7", "#34D399", "#FDE68A", "#16A34A",
       ["#16A34A", "#22C55E", "#F97316", "#EC4899", "#FACC15", "#14B8A6", "#3B82F6"], "lofi", "tropical"),
    _w("miami_pastel_cabanas", "Miami South Beach Pastel Cabanas", "Beaches & Coasts", "beach_water",
       "#7DD3FC", "#A5F3FC", "#FEF3C7", "#F472B6",
       ["#F472B6", "#2DD4BF", "#FDE047", "#A78BFA", "#4ADE80", "#FB7185", "#38BDF8"], "upbeat", "pier"),
    _w("santorini_blue_cove", "Santorini White & Cobalt Cove", "Beaches & Coasts", "beach_water",
       "#2563EB", "#38BDF8", "#F8FAFC", "#0284C7",
       ["#2563EB", "#38BDF8", "#22C55E", "#F43F5E", "#F59E0B", "#14B8A6", "#EC4899"], "lofi", "sailing"),
    _w("pirate_treasure_cove", "Caribbean Shipwreck Treasure Cove", "Beaches & Coasts", "beach_water",
       "#0C4A6E", "#0F766E", "#D97706", "#FACC15",
       ["#FACC15", "#EF4444", "#22C55E", "#14B8A6", "#A855F7", "#F97316", "#4ADE80"], "funny", "tropical"),
    _w("bondi_beach_club", "Bondi Surfer Wave & Umbrella Club", "Beaches & Coasts", "beach_water",
       "#0EA5E9", "#38BDF8", "#FDE68A", "#22C55E",
       ["#22C55E", "#3B82F6", "#FACC15", "#EF4444", "#EC4899", "#14B8A6", "#FB923C"], "upbeat", "surf"),
    _w("mermaid_shell_shallows", "Mermaid Pearl & Shell Shallows", "Beaches & Coasts", "beach_water",
       "#6366F1", "#2DD4BF", "#FDE68A", "#F472B6",
       ["#F472B6", "#2DD4BF", "#C084FC", "#4ADE80", "#FDE047", "#38BDF8", "#FB7185"], "lofi", "tidepool"),
    _w("key_west_kayak_dock", "Key West Kayak & Floatie Lagoon", "Beaches & Coasts", "beach_water",
       "#0284C7", "#10B981", "#FCD34D", "#F97316",
       ["#F97316", "#22C55E", "#EC4899", "#38BDF8", "#FACC15", "#14B8A6", "#A855F7"], "funny", "waterpark"),

    # ================================================================ 5. Arcades & Tech (arcade_tech)
    _w("cyberpunk_alleyway", "Cyberpunk Hologram Alleyway", "Arcades & Tech", "arcade_tech",
       "#07051A", "#160B36", "#1F1547", "#22D3EE",
       ["#22D3EE", "#EC4899", "#4ADE80", "#FACC15", "#A855F7", "#FB7185", "#14B8A6"], "tense", "cyberpunk"),
    _w("akihabara_crt_den", "Akihabara Retro CRT Arcade", "Arcades & Tech", "arcade_tech",
       "#0B0920", "#1E1242", "#281C54", "#F43F5E",
       ["#F43F5E", "#38BDF8", "#4ADE80", "#FACC15", "#A855F7", "#22C55E", "#FB923C"], "upbeat", "retro_crt"),
    _w("kawaii_claw_palace", "Shibuya UFO Claw Machine Palace", "Arcades & Tech", "arcade_tech",
       "#180A2E", "#2D124F", "#3B1B66", "#F472B6",
       ["#F472B6", "#4ADE80", "#38BDF8", "#FDE047", "#C084FC", "#2DD4BF", "#FB7185"], "funny", "claw_palace"),
    _w("outrun_synth_hall", "1986 Outrun Synthwave Arcade", "Arcades & Tech", "arcade_tech",
       "#140729", "#3B0A45", "#230B38", "#EC4899",
       ["#EC4899", "#22D3EE", "#FACC15", "#4ADE80", "#F97316", "#A855F7", "#2DD4BF"], "lofi", "synthwave"),
    _w("mad_robot_workshop", "Tinkerer's Neon Robot Factory", "Arcades & Tech", "arcade_tech",
       "#0B1320", "#16243B", "#1E293B", "#4ADE80",
       ["#4ADE80", "#38BDF8", "#F59E0B", "#EF4444", "#A855F7", "#14B8A6", "#FACC15"], "funny", "robot_lab"),
    _w("holo_vr_deck", "Hyper-Grid VR Simulation Deck", "Arcades & Tech", "arcade_tech",
       "#041421", "#0A2B42", "#0F344D", "#22D3EE",
       ["#22D3EE", "#4ADE80", "#A855F7", "#F472B6", "#FACC15", "#2DD4BF", "#38BDF8"], "tense", "vr_pod"),
    _w("neon_pinball_parlor", "Electric Midnight Pinball Parlor", "Arcades & Tech", "arcade_tech",
       "#140924", "#260F3D", "#331652", "#FACC15",
       ["#FACC15", "#EC4899", "#22D3EE", "#4ADE80", "#F97316", "#A855F7", "#22C55E"], "upbeat", "pinball"),
    _w("quantum_server_core", "Quantum Supercomputer Server Core", "Arcades & Tech", "arcade_tech",
       "#040D14", "#09212E", "#102A3A", "#10B981",
       ["#10B981", "#22D3EE", "#4ADE80", "#3B82F6", "#F59E0B", "#EC4899", "#A855F7"], "tense", "server_room"),
    _w("pixel_gashapon_hall", "Gashapon Capsule Wonderland", "Arcades & Tech", "arcade_tech",
       "#171033", "#291852", "#352166", "#38BDF8",
       ["#38BDF8", "#F472B6", "#4ADE80", "#FACC15", "#A855F7", "#FB923C", "#2DD4BF"], "funny", "claw_palace"),
    _w("mecha_hangar_bay", "Neon Mecha Repair Hangar", "Arcades & Tech", "arcade_tech",
       "#0F172A", "#1E293B", "#334155", "#F97316",
       ["#F97316", "#38BDF8", "#4ADE80", "#EF4444", "#FACC15", "#14B8A6", "#A855F7"], "tense", "robot_lab"),
    _w("vaporwave_mall_tech", "Vaporwave Plaza Tech Corner", "Arcades & Tech", "arcade_tech",
       "#1E1142", "#4A1863", "#2E1959", "#2DD4BF",
       ["#2DD4BF", "#F472B6", "#C084FC", "#4ADE80", "#FDE047", "#38BDF8", "#FB7185"], "lofi", "synthwave"),
    _w("matrix_hacker_vault", "Emerald Code Hacker Bunker", "Arcades & Tech", "arcade_tech",
       "#02120A", "#052B19", "#093B23", "#4ADE80",
       ["#4ADE80", "#22C55E", "#10B981", "#22D3EE", "#FACC15", "#A855F7", "#2DD4BF"], "tense", "server_room"),
    _w("retro_console_museum", "8-Bit Console Cartridge Arcade", "Arcades & Tech", "arcade_tech",
       "#16132E", "#241E4A", "#312A63", "#EF4444",
       ["#EF4444", "#3B82F6", "#FACC15", "#22C55E", "#EC4899", "#14B8A6", "#A855F7"], "upbeat", "retro_crt"),
    _w("neon_vending_alley", "Neo-Osaka Glowing Vending Alley", "Arcades & Tech", "arcade_tech",
       "#0D0A24", "#1F1240", "#29184F", "#EC4899",
       ["#EC4899", "#38BDF8", "#4ADE80", "#FACC15", "#FB923C", "#2DD4BF", "#A855F7"], "lofi", "cyberpunk"),
    _w("laser_tag_labyrinth", "Glow-in-the-Dark Laser Arena", "Arcades & Tech", "arcade_tech",
       "#090418", "#180A38", "#23104D", "#4ADE80",
       ["#4ADE80", "#EC4899", "#22D3EE", "#FACC15", "#A855F7", "#22C55E", "#FB7185"], "upbeat", "vr_pod"),

    # ================================================================ 6. Food & Bakeries (bakery_food)
    _w("conveyor_sushi_bar", "Conveyor Belt Sushi Bar", "Food & Bakeries", "bakery_food",
       "#FFF7ED", "#FFEDD5", "#9A5B32", "#EF4444",
       ["#EF4444", "#F97316", "#22C55E", "#4ADE80", "#FACC15", "#14B8A6", "#EC4899"], "upbeat", "sushi"),
    _w("midnight_ramen_shop", "Steaming Midnight Ramen Bar", "Food & Bakeries", "bakery_food",
       "#291711", "#1B0E0A", "#7C4527", "#F59E0B",
       ["#F59E0B", "#EF4444", "#22C55E", "#84CC16", "#38BDF8", "#F472B6", "#FDE047"], "lofi", "ramen"),
    _w("paris_patisserie", "Parisian Macaron & Tart Patisserie", "Food & Bakeries", "bakery_food",
       "#FFF1F2", "#FFE4E6", "#FBCFE8", "#EC4899",
       ["#F472B6", "#6EE7B7", "#FDE047", "#C084FC", "#7DD3FC", "#4ADE80", "#FB7185"], "lofi", "pastries"),
    _w("florence_gelato_bar", "Florence Rainbow Gelato Parlor", "Food & Bakeries", "bakery_food",
       "#FEFCE8", "#FEF9C3", "#FDE68A", "#06B6D4",
       ["#F472B6", "#4ADE80", "#38BDF8", "#FACC15", "#FB923C", "#2DD4BF", "#C084FC"], "upbeat", "gelato"),
    _w("mexico_taco_cantina", "Fiesta Street Taco & Guac Bar", "Food & Bakeries", "bakery_food",
       "#FFFBEB", "#FEF3C7", "#B45309", "#EF4444",
       ["#EF4444", "#22C55E", "#84CC16", "#FACC15", "#F97316", "#EC4899", "#14B8A6"], "funny", "tacos"),
    _w("hongkong_dimsum_hall", "Hong Kong Bamboo Dim Sum Hall", "Food & Bakeries", "bakery_food",
       "#FEF2F2", "#FEE2E2", "#A16207", "#DC2626",
       ["#DC2626", "#F59E0B", "#22C55E", "#84CC16", "#EC4899", "#14B8A6", "#FDE047"], "upbeat", "dimsum"),
    _w("seattle_espresso_bar", "Artisan Latte & Matcha Cafe", "Food & Bakeries", "bakery_food",
       "#F5F0EB", "#E7DCD0", "#78492A", "#16A34A",
       ["#16A34A", "#4ADE80", "#D97706", "#B45309", "#EC4899", "#38BDF8", "#FACC15"], "lofi", "coffee_bar"),
    _w("wonka_candy_shop", "Giant Swirl Lollipop Candy Shop", "Food & Bakeries", "bakery_food",
       "#FDF4FF", "#FAE8FF", "#F5D0FE", "#D946EF",
       ["#EC4899", "#22C55E", "#38BDF8", "#FACC15", "#A855F7", "#4ADE80", "#FB7185"], "funny", "candy_store"),
    _w("napoli_pizza_oven", "Napoli Wood-Fired Pizzeria", "Food & Bakeries", "bakery_food",
       "#FFF7ED", "#FED7AA", "#9A3412", "#DC2626",
       ["#DC2626", "#22C55E", "#FACC15", "#F97316", "#16A34A", "#38BDF8", "#EC4899"], "upbeat", "pizza"),
    _w("kyoto_matcha_sweets", "Kyoto Matcha Parfait & Mochi Bar", "Food & Bakeries", "bakery_food",
       "#ECFDF5", "#D1FAE5", "#7C5836", "#10B981",
       ["#22C55E", "#4ADE80", "#F472B6", "#FDE047", "#14B8A6", "#FB923C", "#C084FC"], "lofi", "pastries"),
    _w("brooklyn_donut_shop", "Brooklyn Glazed Donut Counter", "Food & Bakeries", "bakery_food",
       "#FDF2F8", "#E0F2FE", "#93C5FD", "#EC4899",
       ["#EC4899", "#4ADE80", "#FACC15", "#38BDF8", "#A855F7", "#FB923C", "#2DD4BF"], "funny", "pastries"),
    _w("boba_pearl_kitchen", "Rainbow Boba Milk Tea Lab", "Food & Bakeries", "bakery_food",
       "#FEFCE8", "#FCE7F3", "#F9A8D4", "#A855F7",
       ["#A855F7", "#4ADE80", "#F472B6", "#FACC15", "#38BDF8", "#2DD4BF", "#FB923C"], "upbeat", "coffee_bar"),
    _w("osaka_okonomiyaki", "Osaka Sizzling Noodle Counter", "Food & Bakeries", "bakery_food",
       "#3B1D14", "#24110B", "#854D0E", "#EF4444",
       ["#EF4444", "#F59E0B", "#22C55E", "#84CC16", "#38BDF8", "#EC4899", "#FDE047"], "upbeat", "ramen"),
    _w("venice_spritz_gelato", "Venice Pistachio Gelato Stand", "Food & Bakeries", "bakery_food",
       "#ECFEFF", "#CFFAFE", "#38BDF8", "#10B981",
       ["#4ADE80", "#10B981", "#FB7185", "#FACC15", "#38BDF8", "#C084FC", "#F97316"], "upbeat", "gelato"),
    _w("tokyo_bento_deli", "Tokyo Colorful Bento & Onigiri Deli", "Food & Bakeries", "bakery_food",
       "#FEF9C3", "#FEF3C7", "#92400E", "#16A34A",
       ["#16A34A", "#22C55E", "#EF4444", "#F59E0B", "#EC4899", "#38BDF8", "#A855F7"], "upbeat", "sushi"),

    # ================================================================ 7. Castles & Libraries (library_castle)
    _w("hogwarts_great_hall", "Hogwarts Grand Spellbook Library", "Castles & Libraries", "library_castle",
       "#1E110A", "#120905", "#5C2E14", "#F59E0B",
       ["#991B1B", "#16A34A", "#1D4ED8", "#7E22CE", "#D97706", "#0D9488", "#FACC15"], "lofi", "wizard_books"),
    _w("alchemist_potion_cellar", "Emerald Alchemist Potion Dungeon", "Castles & Libraries", "library_castle",
       "#0D1917", "#07100E", "#334155", "#22C55E",
       ["#22C55E", "#4ADE80", "#A855F7", "#38BDF8", "#F59E0B", "#EC4899", "#14B8A6"], "tense", "potions"),
    _w("steampunk_clocktower", "Steampunk Brass Clocktower Vault", "Castles & Libraries", "library_castle",
       "#1F1610", "#120C08", "#78492A", "#F59E0B",
       ["#F59E0B", "#D97706", "#10B981", "#38BDF8", "#EF4444", "#84CC16", "#A855F7"], "tense", "clockwork"),
    _w("cathedral_rose_hall", "Stained Glass Cathedral Nave", "Castles & Libraries", "library_castle",
       "#17132B", "#0E0B1C", "#3F3A56", "#FACC15",
       ["#EF4444", "#3B82F6", "#22C55E", "#FACC15", "#A855F7", "#14B8A6", "#EC4899"], "lofi", "stained_glass"),
    _w("alexandria_scrolls", "Ancient Alexandria Scroll Archive", "Castles & Libraries", "library_castle",
       "#3B2616", "#24160B", "#8C5E35", "#F59E0B",
       ["#D97706", "#16A34A", "#DC2626", "#0D9488", "#2563EB", "#84CC16", "#FACC15"], "lofi", "scrolls"),
    _w("knights_royal_armory", "Camelot Knights Royal Armory", "Castles & Libraries", "library_castle",
       "#1E2028", "#11131A", "#475569", "#EF4444",
       ["#EF4444", "#2563EB", "#16A34A", "#FACC15", "#A855F7", "#14B8A6", "#F97316"], "tense", "armory"),
    _w("galileo_observatory", "Starlight Brass Observatory Dome", "Castles & Libraries", "library_castle",
       "#0B1126", "#161E3D", "#5C3D24", "#FACC15",
       ["#FACC15", "#38BDF8", "#22C55E", "#A855F7", "#F97316", "#2DD4BF", "#EC4899"], "lofi", "observatory"),
    _w("dragon_crystal_vault", "Dragon's Emerald Crystal Vault", "Castles & Libraries", "library_castle",
       "#0D1418", "#181024", "#334155", "#10B981",
       ["#10B981", "#4ADE80", "#EF4444", "#38BDF8", "#A855F7", "#FACC15", "#2DD4BF"], "tense", "crypt_gems"),
    _w("oxford_book_gallery", "Oxford Golden Oak Book Gallery", "Castles & Libraries", "library_castle",
       "#2B1910", "#1A0E08", "#6E3E22", "#D97706",
       ["#B91C1C", "#15803D", "#1E40AF", "#B45309", "#6D28D9", "#0F766E", "#65A30D"], "lofi", "wizard_books"),
    _w("witch_herb_conservatory", "Witch's Moonlight Potion Attic", "Castles & Libraries", "library_castle",
       "#1B102E", "#0F081C", "#4C3559", "#4ADE80",
       ["#A855F7", "#4ADE80", "#22C55E", "#FACC15", "#EC4899", "#2DD4BF", "#F97316"], "funny", "potions"),
    _w("prague_astronomical", "Prague Astronomical Clock Hall", "Castles & Libraries", "library_castle",
       "#1C1929", "#0F0D18", "#6B4E2E", "#FBBF24",
       ["#FBBF24", "#2563EB", "#DC2626", "#10B981", "#A855F7", "#14B8A6", "#F97316"], "tense", "clockwork"),
    _w("atlantis_sunken_hall", "Sunken Atlantis Mosaic Library", "Castles & Libraries", "library_castle",
       "#082F49", "#042F2E", "#0F766E", "#2DD4BF",
       ["#2DD4BF", "#38BDF8", "#4ADE80", "#FACC15", "#F472B6", "#A855F7", "#22C55E"], "tense", "stained_glass"),
    _w("samurai_scroll_keep", "Edo Castle Gold Scroll Keep", "Castles & Libraries", "library_castle",
       "#241510", "#140B08", "#78350F", "#EF4444",
       ["#EF4444", "#FACC15", "#16A34A", "#0D9488", "#3B82F6", "#84CC16", "#F97316"], "tense", "scrolls"),
    _w("goblin_treasure_keep", "Goblin King's Treasure Stronghold", "Castles & Libraries", "library_castle",
       "#1A1714", "#0E0C0A", "#52453A", "#FACC15",
       ["#FACC15", "#22C55E", "#10B981", "#EF4444", "#A855F7", "#38BDF8", "#84CC16"], "funny", "crypt_gems"),
    _w("celestial_orrery_keep", "Royal Celestial Orrery Tower", "Castles & Libraries", "library_castle",
       "#0F172A", "#1E1B4B", "#523A28", "#38BDF8",
       ["#38BDF8", "#FACC15", "#4ADE80", "#C084FC", "#F472B6", "#2DD4BF", "#FB923C"], "lofi", "observatory"),

    # ================================================================ 8. Cities & Skylines (city_skyline)
    _w("shibuya_neon_crossing", "Shibuya Neon Billboard Crossing", "Cities & Skylines", "city_skyline",
       "#090B24", "#1C1440", "#1E293B", "#EC4899",
       ["#EC4899", "#22D3EE", "#4ADE80", "#FACC15", "#A855F7", "#FB923C", "#2DD4BF"], "upbeat", "neon_tokyo"),
    _w("brooklyn_brownstones", "Brooklyn Sunset Brownstone Row", "Cities & Skylines", "city_skyline",
       "#FB7185", "#FDBA74", "#7C2D12", "#22C55E",
       ["#B45309", "#DC2626", "#22C55E", "#16A34A", "#3B82F6", "#FACC15", "#14B8A6"], "lofi", "brownstone"),
    _w("amsterdam_canal_row", "Amsterdam Gabled Canal Houses", "Cities & Skylines", "city_skyline",
       "#38BDF8", "#BAE6FD", "#0F766E", "#EF4444",
       ["#EF4444", "#F59E0B", "#16A34A", "#2563EB", "#EC4899", "#14B8A6", "#84CC16"], "upbeat", "canal_europe"),
    _w("cinque_terre_cliffs", "Cinque Terre Pastel Cliff Village", "Cities & Skylines", "city_skyline",
       "#0EA5E9", "#7DD3FC", "#D97706", "#F97316",
       ["#F97316", "#FACC15", "#EC4899", "#22C55E", "#38BDF8", "#16A34A", "#EF4444"], "upbeat", "pastel_hill"),
    _w("neo_seoul_megacity", "Neo-Seoul Skybridge Megacity", "Cities & Skylines", "city_skyline",
       "#06091A", "#161138", "#1E293B", "#22D3EE",
       ["#22D3EE", "#A855F7", "#4ADE80", "#EC4899", "#FACC15", "#2DD4BF", "#38BDF8"], "tense", "cyber_tower"),
    _w("singapore_sky_gardens", "Singapore Lush Rooftop Towers", "Cities & Skylines", "city_skyline",
       "#0284C7", "#BAE6FD", "#334155", "#22C55E",
       ["#22C55E", "#4ADE80", "#10B981", "#38BDF8", "#F59E0B", "#EC4899", "#84CC16"], "upbeat", "rooftop_garden"),
    _w("manhattan_art_deco", "1930s Golden Art Deco Skyline", "Cities & Skylines", "city_skyline",
       "#0F172A", "#312E81", "#1E293B", "#FACC15",
       ["#FACC15", "#F59E0B", "#14B8A6", "#38BDF8", "#EC4899", "#4ADE80", "#A855F7"], "lofi", "art_deco"),
    _w("rainy_paris_alley", "Rainy Paris Umbrella Cafe Lane", "Cities & Skylines", "city_skyline",
       "#1E293B", "#334155", "#475569", "#F59E0B",
       ["#EF4444", "#F59E0B", "#22C55E", "#38BDF8", "#EC4899", "#14B8A6", "#FACC15"], "lofi", "rainy_alley"),
    _w("lisbon_tram_hill", "Lisbon Terracotta Tram Hillside", "Cities & Skylines", "city_skyline",
       "#38BDF8", "#FEF08A", "#C2410C", "#FACC15",
       ["#FACC15", "#F97316", "#22C55E", "#3B82F6", "#EC4899", "#14B8A6", "#EF4444"], "upbeat", "pastel_hill"),
    _w("hongkong_neon_signs", "Hong Kong Layered Neon Street", "Cities & Skylines", "city_skyline",
       "#0B0D24", "#24123B", "#1E293B", "#F43F5E",
       ["#F43F5E", "#22D3EE", "#4ADE80", "#FACC15", "#A855F7", "#FB923C", "#10B981"], "tense", "neon_tokyo"),
    _w("sanfran_painted_row", "San Francisco Painted Ladies Row", "Cities & Skylines", "city_skyline",
       "#60A5FA", "#FBCFE8", "#15803D", "#EC4899",
       ["#F472B6", "#6EE7B7", "#FDE047", "#A78BFA", "#38BDF8", "#4ADE80", "#FB923C"], "upbeat", "brownstone"),
    _w("venice_gondola_canal", "Venice Twilight Canal Facades", "Cities & Skylines", "city_skyline",
       "#312E81", "#F472B6", "#0E7490", "#F59E0B",
       ["#F59E0B", "#EF4444", "#14B8A6", "#22C55E", "#38BDF8", "#EC4899", "#FACC15"], "lofi", "canal_europe"),
    _w("solarpunk_ecopolis", "Solarpunk Green Terrace City", "Cities & Skylines", "city_skyline",
       "#38BDF8", "#A7F3D0", "#F8FAFC", "#22C55E",
       ["#22C55E", "#4ADE80", "#14B8A6", "#FACC15", "#38BDF8", "#F97316", "#84CC16"], "upbeat", "rooftop_garden"),
    _w("london_foggy_soho", "London Rainy Soho Lantern Street", "Cities & Skylines", "city_skyline",
       "#1E293B", "#0F172A", "#334155", "#EF4444",
       ["#EF4444", "#F59E0B", "#10B981", "#38BDF8", "#A855F7", "#22C55E", "#FACC15"], "lofi", "rainy_alley"),
    _w("chicago_jazz_towers", "Jazz Age Emerald & Gold Towers", "Cities & Skylines", "city_skyline",
       "#091A22", "#133642", "#1E293B", "#10B981",
       ["#10B981", "#FACC15", "#38BDF8", "#F43F5E", "#4ADE80", "#A855F7", "#F97316"], "lofi", "art_deco"),

    # ================================================================ 9. Festivals & Fairs (festival_crowd)
    _w("hot_air_balloon_fiesta", "Albuquerque Hot Air Balloon Fiesta", "Festivals & Fairs", "festival_crowd",
       "#0284C7", "#FDBA74", "#15803D", "#F97316",
       ["#EF4444", "#FACC15", "#22C55E", "#3B82F6", "#EC4899", "#14B8A6", "#F97316"], "upbeat", "balloons"),
    _w("midnight_ferris_fair", "Neon Ferris Wheel Boardwalk Fair", "Festivals & Fairs", "festival_crowd",
       "#0F1035", "#311B5C", "#1E1B4B", "#EC4899",
       ["#EC4899", "#22D3EE", "#4ADE80", "#FACC15", "#A855F7", "#FB923C", "#2DD4BF"], "upbeat", "carnival"),
    _w("coachella_desert_stage", "Sunset Desert Music Festival", "Festivals & Fairs", "festival_crowd",
       "#7C3AED", "#FB7185", "#B45309", "#FACC15",
       ["#FACC15", "#EC4899", "#4ADE80", "#38BDF8", "#F97316", "#2DD4BF", "#A855F7"], "upbeat", "music_stage"),
    _w("chiangmai_sky_lanterns", "Chiang Mai Floating Lantern Night", "Festivals & Fairs", "festival_crowd",
       "#090D24", "#24193D", "#3B1E14", "#F59E0B",
       ["#F59E0B", "#FDE047", "#FB923C", "#4ADE80", "#EC4899", "#38BDF8", "#14B8A6"], "lofi", "lantern_fest"),
    _w("tokyo_hanabi_fireworks", "Tokyo Summer Fireworks Festival", "Festivals & Fairs", "festival_crowd",
       "#080B1F", "#1B1E47", "#1E293B", "#F43F5E",
       ["#F43F5E", "#FACC15", "#4ADE80", "#38BDF8", "#A855F7", "#FB923C", "#2DD4BF"], "upbeat", "fireworks"),
    _w("rio_carnival_parade", "Rio Samba Carnival Float Parade", "Festivals & Fairs", "festival_crowd",
       "#1D4ED8", "#7C3AED", "#1E1B4B", "#FACC15",
       ["#FACC15", "#22C55E", "#EC4899", "#38BDF8", "#F97316", "#4ADE80", "#EF4444"], "upbeat", "parade"),
    _w("vintage_bigtop_circus", "Starlight Big-Top Circus Arena", "Festivals & Fairs", "festival_crowd",
       "#7F1D1D", "#450A0A", "#92400E", "#FACC15",
       ["#EF4444", "#FACC15", "#22C55E", "#3B82F6", "#EC4899", "#14B8A6", "#F97316"], "funny", "circus"),
    _w("vienna_winter_market", "Vienna Twinkling Winter Fair", "Festivals & Fairs", "festival_crowd",
       "#0F172A", "#1E3A5F", "#78350F", "#22C55E",
       ["#EF4444", "#22C55E", "#16A34A", "#FACC15", "#38BDF8", "#EC4899", "#F97316"], "lofi", "holiday_fair"),
    _w("cappadocia_dawn_balloons", "Cappadocia Sunrise Balloon Valley", "Festivals & Fairs", "festival_crowd",
       "#FB7185", "#FDE68A", "#B45309", "#F59E0B",
       ["#EF4444", "#F59E0B", "#14B8A6", "#22C55E", "#3B82F6", "#EC4899", "#A855F7"], "lofi", "balloons"),
    _w("county_prize_midway", "Sunny County Fair Prize Midway", "Festivals & Fairs", "festival_crowd",
       "#38BDF8", "#BAE6FD", "#15803D", "#EF4444",
       ["#EF4444", "#FACC15", "#22C55E", "#EC4899", "#3B82F6", "#84CC16", "#F97316"], "funny", "carnival"),
    _w("mardi_gras_confetti", "New Orleans Confetti Parade", "Festivals & Fairs", "festival_crowd",
       "#2E1065", "#4C1D95", "#1E1B4B", "#4ADE80",
       ["#A855F7", "#4ADE80", "#FACC15", "#22C55E", "#EC4899", "#38BDF8", "#F97316"], "upbeat", "parade"),
    _w("electric_rave_stage", "Neon Bass Laser Music Stage", "Festivals & Fairs", "festival_crowd",
       "#07041A", "#1E0B42", "#140A2E", "#22D3EE",
       ["#22D3EE", "#EC4899", "#4ADE80", "#FACC15", "#A855F7", "#2DD4BF", "#FB7185"], "upbeat", "music_stage"),
    _w("harbor_newyear_burst", "Harbor Midnight Fireworks Bash", "Festivals & Fairs", "festival_crowd",
       "#060B21", "#0F2447", "#1E293B", "#FACC15",
       ["#FACC15", "#38BDF8", "#4ADE80", "#EC4899", "#F97316", "#A855F7", "#2DD4BF"], "upbeat", "fireworks"),
    _w("moon_cake_lanterns", "Mid-Autumn Paper Lantern Fair", "Festivals & Fairs", "festival_crowd",
       "#1E1B4B", "#451A03", "#78350F", "#FACC15",
       ["#EF4444", "#FACC15", "#22C55E", "#F97316", "#EC4899", "#14B8A6", "#38BDF8"], "lofi", "lantern_fest"),
    _w("pastel_balloon_circus", "Pastel Confetti Circus Carnival", "Festivals & Fairs", "festival_crowd",
       "#FDF2F8", "#E0E7FF", "#F9A8D4", "#EC4899",
       ["#F472B6", "#6EE7B7", "#FDE047", "#A78BFA", "#38BDF8", "#4ADE80", "#FB923C"], "funny", "circus"),

    # ================================================================ 10. Space & Cosmos (cosmic_galaxy)
    _w("saturn_ring_belt", "Saturn Golden Ring Belt", "Space & Cosmos", "cosmic_galaxy",
       "#040514", "#150D38", "#1E1B4B", "#F59E0B",
       ["#F59E0B", "#38BDF8", "#4ADE80", "#EC4899", "#A855F7", "#2DD4BF", "#FACC15"], "lofi", "ringed_planets"),
    _w("emerald_asteroid_belt", "Emerald Ore Asteroid Field", "Space & Cosmos", "cosmic_galaxy",
       "#060917", "#0F1E2E", "#1E293B", "#4ADE80",
       ["#4ADE80", "#10B981", "#38BDF8", "#F97316", "#A855F7", "#FACC15", "#2DD4BF"], "tense", "asteroid_belt"),
    _w("orbital_space_hub", "Alpha Orbital Space Station Hub", "Space & Cosmos", "cosmic_galaxy",
       "#050A1A", "#0E1D3B", "#334155", "#38BDF8",
       ["#38BDF8", "#FACC15", "#4ADE80", "#EC4899", "#F97316", "#2DD4BF", "#A855F7"], "tense", "space_station"),
    _w("prism_nebula_crystals", "Prism Nebula Crystal Cluster", "Space & Cosmos", "cosmic_galaxy",
       "#0B0521", "#260B45", "#1E1B4B", "#EC4899",
       ["#EC4899", "#22D3EE", "#4ADE80", "#A855F7", "#FDE047", "#2DD4BF", "#FB7185"], "lofi", "nebula_crystals"),
    _w("retro_ufo_armada", "Retro Flying Saucer Traffic Jam", "Space & Cosmos", "cosmic_galaxy",
       "#070B1E", "#13213D", "#1E293B", "#4ADE80",
       ["#4ADE80", "#22C55E", "#EC4899", "#38BDF8", "#FACC15", "#A855F7", "#FB923C"], "funny", "ufo_fleet"),
    _w("candy_exoplanet_moons", "Pastel Alien Moons & Comets", "Space & Cosmos", "cosmic_galaxy",
       "#130A2E", "#2B1454", "#311B5C", "#F472B6",
       ["#F472B6", "#6EE7B7", "#38BDF8", "#FDE047", "#C084FC", "#4ADE80", "#FB923C"], "funny", "alien_moons"),
    _w("perseid_comet_shower", "Perseid Glowing Comet Shower", "Space & Cosmos", "cosmic_galaxy",
       "#04081A", "#101E42", "#1E293B", "#22D3EE",
       ["#22D3EE", "#FACC15", "#4ADE80", "#EC4899", "#A855F7", "#38BDF8", "#2DD4BF"], "upbeat", "comet_shower"),
    _w("event_horizon_vortex", "Event Horizon Black Hole Vortex", "Space & Cosmos", "cosmic_galaxy",
       "#05030D", "#1F0C2E", "#181026", "#F97316",
       ["#F97316", "#FACC15", "#EC4899", "#22D3EE", "#4ADE80", "#A855F7", "#2DD4BF"], "tense", "black_hole"),
    _w("jupiter_storm_moons", "Jupiter Red Storm & Ice Moons", "Space & Cosmos", "cosmic_galaxy",
       "#0A0614", "#29141C", "#3B1E1A", "#F97316",
       ["#F97316", "#F59E0B", "#38BDF8", "#4ADE80", "#EC4899", "#14B8A6", "#FDE047"], "tense", "ringed_planets"),
    _w("galactic_junkyard", "Orbiting Satellite Scrapyard", "Space & Cosmos", "cosmic_galaxy",
       "#080C18", "#162033", "#334155", "#FACC15",
       ["#FACC15", "#38BDF8", "#22C55E", "#EF4444", "#A855F7", "#14B8A6", "#FB923C"], "funny", "asteroid_belt"),
    _w("martian_dome_colony", "Mars Bioluminescent Dome Colony", "Space & Cosmos", "cosmic_galaxy",
       "#1C0B0A", "#451A14", "#7C2D12", "#4ADE80",
       ["#F97316", "#4ADE80", "#22D3EE", "#FACC15", "#EC4899", "#22C55E", "#A855F7"], "upbeat", "space_station"),
    _w("aurora_comet_drift", "Aurora Borealis Star Drift", "Space & Cosmos", "cosmic_galaxy",
       "#04121C", "#0B2E3B", "#103B4A", "#4ADE80",
       ["#4ADE80", "#2DD4BF", "#38BDF8", "#A855F7", "#FACC15", "#22C55E", "#EC4899"], "lofi", "comet_shower"),
    _w("alien_party_nebula", "Disco Alien Saucer Nebula", "Space & Cosmos", "cosmic_galaxy",
       "#12062B", "#2E0E59", "#241145", "#4ADE80",
       ["#4ADE80", "#EC4899", "#FACC15", "#22D3EE", "#A855F7", "#22C55E", "#FB7185"], "funny", "ufo_fleet"),
    _w("supernova_gem_bloom", "Supernova Diamond Star Bloom", "Space & Cosmos", "cosmic_galaxy",
       "#0A061C", "#291042", "#1E1B4B", "#38BDF8",
       ["#38BDF8", "#F472B6", "#FACC15", "#4ADE80", "#C084FC", "#2DD4BF", "#FB923C"], "tense", "nebula_crystals"),
    _w("wormhole_portal_ring", "Quantum Wormhole Star Gate", "Space & Cosmos", "cosmic_galaxy",
       "#06051A", "#0D243B", "#162A45", "#22D3EE",
       ["#22D3EE", "#A855F7", "#4ADE80", "#EC4899", "#FACC15", "#14B8A6", "#38BDF8"], "tense", "black_hole"),

    # ================================================================ 11. Cozy Rooms (cozy_room)
    _w("lofi_study_bedroom", "Lo-Fi Rainy Study Bedroom", "Cozy Rooms", "cozy_room",
       "#2B1F3D", "#1B1329", "#7C4D32", "#F59E0B",
       ["#F59E0B", "#EC4899", "#4ADE80", "#38BDF8", "#A855F7", "#14B8A6", "#FDE047"], "lofi", "lofi_desk"),
    _w("sunlit_plant_loft", "Sunlit Jungle Plant Loft", "Cozy Rooms", "cozy_room",
       "#FEF9EF", "#F3E5D0", "#A66E46", "#22C55E",
       ["#22C55E", "#16A34A", "#84CC16", "#EA580C", "#F59E0B", "#14B8A6", "#EC4899"], "lofi", "plant_studio"),
    _w("paris_artist_atelier", "Montmartre Painter's Atelier", "Cozy Rooms", "cozy_room",
       "#FFF7ED", "#FDE68A", "#925730", "#EF4444",
       ["#EF4444", "#3B82F6", "#22C55E", "#FACC15", "#EC4899", "#A855F7", "#14B8A6"], "lofi", "art_atelier"),
    _w("indie_music_studio", "Indie Vinyl & Guitar Studio", "Cozy Rooms", "cozy_room",
       "#241A2E", "#150F1C", "#6E4328", "#F97316",
       ["#F97316", "#38BDF8", "#22C55E", "#EC4899", "#FACC15", "#14B8A6", "#A855F7"], "lofi", "music_room"),
    _w("rgb_streamer_den", "RGB Neon Gamer Streamer Den", "Cozy Rooms", "cozy_room",
       "#0F0B24", "#1C1442", "#27272A", "#22D3EE",
       ["#22D3EE", "#EC4899", "#4ADE80", "#A855F7", "#FACC15", "#2DD4BF", "#FB7185"], "upbeat", "gaming_den"),
    _w("rainbow_yarn_nook", "Cozy Knitting & Craft Nook", "Cozy Rooms", "cozy_room",
       "#FDF2F8", "#FCE7F3", "#B07A54", "#EC4899",
       ["#EC4899", "#4ADE80", "#FACC15", "#38BDF8", "#A855F7", "#FB923C", "#2DD4BF"], "lofi", "craft_nook"),
    _w("glass_roof_solarium", "Victorian Greenhouse Solarium", "Cozy Rooms", "cozy_room",
       "#ECFDF5", "#D1FAE5", "#8B5E3C", "#16A34A",
       ["#16A34A", "#22C55E", "#84CC16", "#F472B6", "#FACC15", "#14B8A6", "#38BDF8"], "lofi", "greenhouse_loft"),
    _w("tokyo_cat_cafe", "Tokyo Cozy Cat Cafe Lounge", "Cozy Rooms", "cozy_room",
       "#FFFBEB", "#FEF3C7", "#A16207", "#F97316",
       ["#F97316", "#22C55E", "#F472B6", "#38BDF8", "#FACC15", "#14B8A6", "#A855F7"], "funny", "cat_cafe"),
    _w("treehouse_hangout", "Fairy-Light Treehouse Hideout", "Cozy Rooms", "cozy_room",
       "#2E1E14", "#1B110B", "#784421", "#4ADE80",
       ["#4ADE80", "#22C55E", "#FACC15", "#EF4444", "#38BDF8", "#EC4899", "#F97316"], "lofi", "plant_studio"),
    _w("midnight_coder_desk", "Midnight Coffee & Code Desk", "Cozy Rooms", "cozy_room",
       "#0F172A", "#1E293B", "#475569", "#4ADE80",
       ["#4ADE80", "#38BDF8", "#FACC15", "#EC4899", "#A855F7", "#14B8A6", "#FB923C"], "lofi", "lofi_desk"),
    _w("pastel_kpop_room", "Pastel Sticker & Plushie Bedroom", "Cozy Rooms", "cozy_room",
       "#F5F3FF", "#EDE9FE", "#C4B5FD", "#EC4899",
       ["#F472B6", "#6EE7B7", "#A78BFA", "#FDE047", "#38BDF8", "#86EFAC", "#FB7185"], "upbeat", "craft_nook"),
    _w("retro_synth_attic", "Analog Synth & Cassette Attic", "Cozy Rooms", "cozy_room",
       "#1E162B", "#120D1C", "#7C4527", "#EC4899",
       ["#EC4899", "#22D3EE", "#4ADE80", "#FACC15", "#F97316", "#A855F7", "#2DD4BF"], "lofi", "music_room"),
    _w("watercolor_sunroom", "Sunlit Watercolor Art Sunroom", "Cozy Rooms", "cozy_room",
       "#F0F9FF", "#E0F2FE", "#9A633C", "#0EA5E9",
       ["#0EA5E9", "#EC4899", "#22C55E", "#FACC15", "#A855F7", "#14B8A6", "#F97316"], "lofi", "art_atelier"),
    _w("herb_witch_kitchen", "Cottagecore Dried Herb Kitchen", "Cozy Rooms", "cozy_room",
       "#FEF3C7", "#FDE68A", "#78492A", "#16A34A",
       ["#16A34A", "#22C55E", "#84CC16", "#DC2626", "#F59E0B", "#0D9488", "#A855F7"], "lofi", "greenhouse_loft"),
    _w("midnight_esports_room", "Neon Setup & Toy Shelf Room", "Cozy Rooms", "cozy_room",
       "#090D1F", "#171136", "#1E293B", "#A855F7",
       ["#A855F7", "#22D3EE", "#4ADE80", "#EC4899", "#FACC15", "#FB923C", "#2DD4BF"], "upbeat", "gaming_den"),

    # ================================================================ 12. Aquariums & Zoos (aquarium_zoo)
    _w("giant_jellyfish_tank", "Giant Glowing Jellyfish Tank", "Aquariums & Zoos", "aquarium_zoo",
       "#030B24", "#081C47", "#0F2942", "#22D3EE",
       ["#EC4899", "#22D3EE", "#4ADE80", "#A855F7", "#FACC15", "#2DD4BF", "#FB7185"], "lofi", "jellyfish"),
    _w("great_barrier_tank", "Great Barrier Coral Reef Tank", "Aquariums & Zoos", "aquarium_zoo",
       "#0284C7", "#0C4A6E", "#0F766E", "#F97316",
       ["#F97316", "#EC4899", "#22C55E", "#FACC15", "#38BDF8", "#14B8A6", "#A855F7"], "upbeat", "coral_reef"),
    _w("monterey_kelp_forest", "Monterey Giant Kelp Aquarium", "Aquariums & Zoos", "aquarium_zoo",
       "#047857", "#064E3B", "#065F46", "#4ADE80",
       ["#22C55E", "#4ADE80", "#14B8A6", "#F97316", "#FACC15", "#38BDF8", "#84CC16"], "lofi", "kelp_forest"),
    _w("tropical_bird_aviary", "Glass Dome Tropical Bird Aviary", "Aquariums & Zoos", "aquarium_zoo",
       "#7DD3FC", "#A7F3D0", "#15803D", "#F43F5E",
       ["#F43F5E", "#FACC15", "#22C55E", "#38BDF8", "#F97316", "#4ADE80", "#EC4899"], "upbeat", "aviary"),
    _w("monarch_butterfly_dome", "Rainbow Butterfly Conservatory", "Aquariums & Zoos", "aquarium_zoo",
       "#BAE6FD", "#DCFCE7", "#16A34A", "#F97316",
       ["#F97316", "#EC4899", "#38BDF8", "#22C55E", "#FACC15", "#A855F7", "#4ADE80"], "lofi", "butterfly_dome"),
    _w("dart_frog_terrarium", "Rainforest Frog Glass Terrarium", "Aquariums & Zoos", "aquarium_zoo",
       "#064E3B", "#14532D", "#3F2E21", "#84CC16",
       ["#22C55E", "#84CC16", "#4ADE80", "#38BDF8", "#F97316", "#EF4444", "#FACC15"], "funny", "terrarium"),
    _w("antarctic_penguin_pool", "Penguin Splash Ice Habitat", "Aquariums & Zoos", "aquarium_zoo",
       "#0284C7", "#0E7490", "#E0F2FE", "#38BDF8",
       ["#38BDF8", "#2DD4BF", "#F97316", "#FACC15", "#22C55E", "#EC4899", "#4ADE80"], "funny", "penguin_ice"),
    _w("imperial_koi_garden", "Kyoto Imperial Koi Lotus Pond", "Aquariums & Zoos", "aquarium_zoo",
       "#065F46", "#0F766E", "#115E59", "#F97316",
       ["#F97316", "#EF4444", "#22C55E", "#4ADE80", "#F472B6", "#FACC15", "#14B8A6"], "lofi", "koi_pond"),
    _w("deep_sea_abyss_tank", "Bioluminescent Deep Sea Tank", "Aquariums & Zoos", "aquarium_zoo",
       "#020617", "#0A192F", "#0F172A", "#2DD4BF",
       ["#2DD4BF", "#4ADE80", "#38BDF8", "#EC4899", "#A855F7", "#FACC15", "#22D3EE"], "tense", "jellyfish"),
    _w("clownfish_anemone_bay", "Clownfish & Anemone Reef Wall", "Aquariums & Zoos", "aquarium_zoo",
       "#0369A1", "#075985", "#155E75", "#FB923C",
       ["#FB923C", "#F472B6", "#4ADE80", "#FACC15", "#2DD4BF", "#A855F7", "#38BDF8"], "upbeat", "coral_reef"),
    _w("flamingo_lagoon_zoo", "Pink Flamingo Botanical Aviary", "Aquariums & Zoos", "aquarium_zoo",
       "#BAE6FD", "#FCE7F3", "#15803D", "#EC4899",
       ["#EC4899", "#F472B6", "#22C55E", "#4ADE80", "#38BDF8", "#FACC15", "#14B8A6"], "funny", "aviary"),
    _w("gecko_moss_vivarium", "Emerald Gecko & Moss Vivarium", "Aquariums & Zoos", "aquarium_zoo",
       "#14532D", "#052E16", "#451A03", "#4ADE80",
       ["#4ADE80", "#22C55E", "#84CC16", "#FACC15", "#F97316", "#14B8A6", "#EC4899"], "lofi", "terrarium"),
    _w("sea_otter_kelp_bay", "Sea Otter Sunlit Kelp Cove", "Aquariums & Zoos", "aquarium_zoo",
       "#0D9488", "#065F46", "#0F766E", "#F59E0B",
       ["#22C55E", "#14B8A6", "#4ADE80", "#F59E0B", "#38BDF8", "#F472B6", "#84CC16"], "upbeat", "kelp_forest"),
    _w("polar_puffin_cliff", "Arctic Puffin & Iceberg Tank", "Aquariums & Zoos", "aquarium_zoo",
       "#0369A1", "#164E63", "#CFFAFE", "#F97316",
       ["#38BDF8", "#F97316", "#2DD4BF", "#FACC15", "#4ADE80", "#EF4444", "#A855F7"], "upbeat", "penguin_ice"),
    _w("morpho_glass_garden", "Blue Morpho Orchid Butterfly Hall", "Aquariums & Zoos", "aquarium_zoo",
       "#0F766E", "#065F46", "#14532D", "#38BDF8",
       ["#38BDF8", "#22C55E", "#4ADE80", "#EC4899", "#FACC15", "#A855F7", "#2DD4BF"], "lofi", "butterfly_dome"),

    # ================================================================ 13. Sports & Arenas (sports_stadium)
    _w("skatepark_graffiti", "Venice Graffiti Skatepark Bowl", "Sports & Arenas", "sports_stadium",
       "#0EA5E9", "#FDBA74", "#64748B", "#EC4899",
       ["#EC4899", "#FACC15", "#22C55E", "#38BDF8", "#F97316", "#A855F7", "#4ADE80"], "upbeat", "skatepark"),
    _w("streetball_neon_court", "Downtown Sunset Streetball Court", "Sports & Arenas", "sports_stadium",
       "#1E1B4B", "#7C2D12", "#EA580C", "#FACC15",
       ["#F97316", "#38BDF8", "#22C55E", "#FACC15", "#EC4899", "#14B8A6", "#A855F7"], "upbeat", "basketball"),
    _w("champions_soccer_bowl", "Champions Floodlit Soccer Arena", "Sports & Arenas", "sports_stadium",
       "#0F172A", "#1E3A5F", "#15803D", "#4ADE80",
       ["#22C55E", "#4ADE80", "#EF4444", "#3B82F6", "#FACC15", "#14B8A6", "#EC4899"], "upbeat", "soccer_pitch"),
    _w("aspen_ski_chalet", "Aspen Snowboard & Ski Rack Lodge", "Sports & Arenas", "sports_stadium",
       "#0284C7", "#E0F2FE", "#78350F", "#EF4444",
       ["#EF4444", "#38BDF8", "#22C55E", "#FACC15", "#EC4899", "#14B8A6", "#F97316"], "upbeat", "ski_lodge"),
    _w("cosmic_bowling_alley", "Cosmic Neon Midnight Bowling", "Sports & Arenas", "sports_stadium",
       "#09061E", "#241145", "#451A03", "#EC4899",
       ["#EC4899", "#22D3EE", "#4ADE80", "#FACC15", "#A855F7", "#FB923C", "#2DD4BF"], "funny", "bowling"),
    _w("northshore_surf_shack", "North Shore Surf Gear Shack", "Sports & Arenas", "sports_stadium",
       "#0EA5E9", "#7DD3FC", "#925730", "#14B8A6",
       ["#14B8A6", "#22C55E", "#FACC15", "#EC4899", "#F97316", "#38BDF8", "#84CC16"], "upbeat", "surf_shack"),
    _w("fenway_baseball_park", "Classic Night Baseball Ballpark", "Sports & Arenas", "sports_stadium",
       "#0F172A", "#1E293B", "#166534", "#EF4444",
       ["#EF4444", "#22C55E", "#FACC15", "#3B82F6", "#F97316", "#14B8A6", "#EC4899"], "upbeat", "baseball"),
    _w("world_esports_stage", "World Championship Esports Arena", "Sports & Arenas", "sports_stadium",
       "#060818", "#18103D", "#1E293B", "#22D3EE",
       ["#22D3EE", "#EC4899", "#4ADE80", "#FACC15", "#A855F7", "#FB7185", "#2DD4BF"], "tense", "esports_arena"),
    _w("tokyo_bmx_ramps", "Tokyo Neon BMX & Skate Park", "Sports & Arenas", "sports_stadium",
       "#0F172A", "#312E81", "#334155", "#4ADE80",
       ["#4ADE80", "#EC4899", "#22D3EE", "#FACC15", "#F97316", "#A855F7", "#22C55E"], "upbeat", "skatepark"),
    _w("retro_gym_bleachers", "Retro Varsity Basketball Gym", "Sports & Arenas", "sports_stadium",
       "#1E293B", "#334155", "#B45309", "#F59E0B",
       ["#EF4444", "#3B82F6", "#FACC15", "#22C55E", "#F97316", "#14B8A6", "#A855F7"], "upbeat", "basketball"),
    _w("wimbledon_grass_court", "Emerald Grass Tennis Stadium", "Sports & Arenas", "sports_stadium",
       "#0284C7", "#BAE6FD", "#15803D", "#84CC16",
       ["#84CC16", "#22C55E", "#A855F7", "#FACC15", "#38BDF8", "#EC4899", "#14B8A6"], "upbeat", "soccer_pitch"),
    _w("swiss_glacier_slopes", "Zermatt Powder Snowpark Racks", "Sports & Arenas", "sports_stadium",
       "#1D4ED8", "#DBEAFE", "#475569", "#F97316",
       ["#F97316", "#22C55E", "#38BDF8", "#EC4899", "#FACC15", "#14B8A6", "#A855F7"], "upbeat", "ski_lodge"),
    _w("vintage_50s_lanes", "1950s Pastel Diner Bowling Lanes", "Sports & Arenas", "sports_stadium",
       "#164E63", "#0E7490", "#9A5B32", "#F472B6",
       ["#F472B6", "#2DD4BF", "#FACC15", "#4ADE80", "#38BDF8", "#FB923C", "#C084FC"], "funny", "bowling"),
    _w("malibu_board_club", "Malibu Vintage Board & Trophy Club", "Sports & Arenas", "sports_stadium",
       "#38BDF8", "#FDE68A", "#A16207", "#22C55E",
       ["#22C55E", "#F97316", "#38BDF8", "#EC4899", "#FACC15", "#14B8A6", "#EF4444"], "lofi", "surf_shack"),
    _w("summer_home_run_park", "Golden Hour Home Run Stadium", "Sports & Arenas", "sports_stadium",
       "#FB7185", "#FDE047", "#15803D", "#22C55E",
       ["#22C55E", "#EF4444", "#3B82F6", "#FACC15", "#F97316", "#14B8A6", "#EC4899"], "upbeat", "baseball"),

    # ================================================================ 14. Gardens & Farms (garden_farm)
    _w("sunflower_windmill", "Sunflower Windmill Valley Farm", "Gardens & Farms", "garden_farm",
       "#38BDF8", "#BAE6FD", "#15803D", "#FACC15",
       ["#FACC15", "#22C55E", "#16A34A", "#EF4444", "#F97316", "#84CC16", "#38BDF8"], "upbeat", "sunflower_farm"),
    _w("autumn_pumpkin_patch", "Harvest Pumpkin & Cider Farm", "Gardens & Farms", "garden_farm",
       "#F97316", "#FDE68A", "#78350F", "#EA580C",
       ["#EA580C", "#F59E0B", "#16A34A", "#84CC16", "#DC2626", "#14B8A6", "#FACC15"], "funny", "pumpkin_patch"),
    _w("dutch_tulip_windmill", "Holland Rainbow Tulip Windmills", "Gardens & Farms", "garden_farm",
       "#38BDF8", "#E0F2FE", "#16A34A", "#EC4899",
       ["#EF4444", "#FACC15", "#EC4899", "#22C55E", "#A855F7", "#84CC16", "#F97316"], "upbeat", "tulip_windmill"),
    _w("tuscany_grape_vineyard", "Tuscany Sunlit Grape Vineyard", "Gardens & Farms", "garden_farm",
       "#60A5FA", "#FEF3C7", "#3F6212", "#7E22CE",
       ["#7E22CE", "#22C55E", "#84CC16", "#F59E0B", "#EC4899", "#16A34A", "#EF4444"], "lofi", "vineyard"),
    _w("kew_botanical_glass", "Kew Royal Glass Botanical Garden", "Gardens & Farms", "garden_farm",
       "#BAE6FD", "#DCFCE7", "#15803D", "#10B981",
       ["#10B981", "#22C55E", "#EC4899", "#FACC15", "#38BDF8", "#A855F7", "#84CC16"], "lofi", "botanical_glass"),
    _w("honeycrisp_orchard", "Honeycrisp Apple & Peach Orchard", "Gardens & Farms", "garden_farm",
       "#7DD3FC", "#FEF9C3", "#166534", "#EF4444",
       ["#EF4444", "#22C55E", "#4ADE80", "#F59E0B", "#EC4899", "#84CC16", "#38BDF8"], "upbeat", "orchard"),
    _w("provence_lavender_row", "Provence Purple Lavender Hills", "Gardens & Farms", "garden_farm",
       "#93C5FD", "#F5D0FE", "#4D7C0F", "#8B5CF6",
       ["#8B5CF6", "#A855F7", "#22C55E", "#84CC16", "#FACC15", "#EC4899", "#14B8A6"], "lofi", "lavender_hills"),
    _w("kyoto_bonsai_zen", "Kyoto Moss & Bonsai Zen Garden", "Gardens & Farms", "garden_farm",
       "#BAE6FD", "#E2E8F0", "#D6D3D1", "#16A34A",
       ["#16A34A", "#22C55E", "#EF4444", "#F472B6", "#84CC16", "#14B8A6", "#F59E0B"], "lofi", "zen_garden"),
    _w("strawberry_berry_farm", "Sunny Strawberry Picking Rows", "Gardens & Farms", "garden_farm",
       "#38BDF8", "#E0F2FE", "#15803D", "#EF4444",
       ["#EF4444", "#22C55E", "#4ADE80", "#FACC15", "#EC4899", "#84CC16", "#38BDF8"], "upbeat", "orchard"),
    _w("citrus_lemon_grove", "Amalfi Golden Lemon Grove", "Gardens & Farms", "garden_farm",
       "#0EA5E9", "#FEF08A", "#166534", "#FACC15",
       ["#FACC15", "#22C55E", "#16A34A", "#F97316", "#38BDF8", "#84CC16", "#EC4899"], "upbeat", "orchard"),
    _w("english_rose_maze", "English Cottage Rose Hedge Maze", "Gardens & Farms", "garden_farm",
       "#93C5FD", "#FCE7F3", "#15803D", "#EC4899",
       ["#EC4899", "#F43F5E", "#22C55E", "#4ADE80", "#FACC15", "#A855F7", "#14B8A6"], "lofi", "botanical_glass"),
    _w("hemp_veggie_allotment", "Cozy Veggie Patch & Red Barn", "Gardens & Farms", "garden_farm",
       "#38BDF8", "#DCFCE7", "#78350F", "#22C55E",
       ["#22C55E", "#84CC16", "#EF4444", "#F97316", "#FACC15", "#14B8A6", "#A855F7"], "funny", "pumpkin_patch"),
    _w("hokkaido_flower_hills", "Hokkaido Rainbow Flower Hills", "Gardens & Farms", "garden_farm",
       "#60A5FA", "#E0F2FE", "#16A34A", "#F472B6",
       ["#F472B6", "#FACC15", "#22C55E", "#A855F7", "#F97316", "#4ADE80", "#38BDF8"], "upbeat", "tulip_windmill"),
    _w("napa_harvest_terrace", "Napa Golden Harvest Vineyard", "Gardens & Farms", "garden_farm",
       "#FDBA74", "#FEF3C7", "#4D7C0F", "#A855F7",
       ["#A855F7", "#84CC16", "#22C55E", "#F59E0B", "#EF4444", "#14B8A6", "#FACC15"], "lofi", "vineyard"),
    _w("honeybee_meadow_farm", "Wildflower & Beehive Meadow Farm", "Gardens & Farms", "garden_farm",
       "#7DD3FC", "#FEF9C3", "#16A34A", "#FACC15",
       ["#FACC15", "#22C55E", "#4ADE80", "#EC4899", "#F97316", "#38BDF8", "#A855F7"], "upbeat", "sunflower_farm"),
]

WORLD_BY_ID: dict[str, dict[str, Any]] = {w["id"]: w for w in WORLD_SPECS}


# ------------------------------------------------------------------ Shared Fast Drawing Helpers
def _qimage_to_bgr(img: QImage) -> np.ndarray:
    """Fast zero-overhead QImage -> contiguous uint8 BGR numpy array."""
    w, h = img.width(), img.height()
    if sys.byteorder == "little" and img.format() in (
        QImage.Format.Format_ARGB32_Premultiplied,
        QImage.Format.Format_ARGB32,
        QImage.Format.Format_RGB32,
    ):
        arr = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, img.bytesPerLine())[:, : w * 4].reshape(h, w, 4)
        return arr[..., :3].copy()
    conv = img.convertToFormat(QImage.Format.Format_RGBA8888)
    arr = np.frombuffer(conv.constBits(), dtype=np.uint8).reshape(h, conv.bytesPerLine())[:, : w * 4].reshape(h, w, 4)
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)


def _fill_vgrad(p: QPainter, w: float, h: float, c_top: str, c_bot: str, c_mid: str | None = None) -> None:
    g = QLinearGradient(0, 0, 0, h)
    g.setColorAt(0.0, QColor(c_top))
    if c_mid is not None:
        g.setColorAt(0.5, QColor(c_mid))
    g.setColorAt(1.0, QColor(c_bot))
    p.fillRect(QRectF(0, 0, w, h), g)


def _draw_glow(p: QPainter, cx: float, cy: float, r: float, color: QColor | str, alpha: int = 105) -> None:
    col = QColor(color)
    col.setAlpha(alpha)
    rg = QRadialGradient(QPointF(cx, cy), r)
    rg.setColorAt(0.0, col)
    rg.setColorAt(1.0, QColor(0, 0, 0, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(rg)
    p.drawEllipse(QPointF(cx, cy), r, r)


def _draw_star(p: QPainter, cx: float, cy: float, r_out: float, r_in: float, col: QColor | str, pen: QPen | None = None) -> None:
    pts: list[QPointF] = []
    for k in range(10):
        ang = math.radians(k * 36 - 90)
        r = r_out if k % 2 == 0 else r_in
        pts.append(QPointF(cx + math.cos(ang) * r, cy + math.sin(ang) * r))
    p.setPen(pen if pen is not None else Qt.PenStyle.NoPen)
    p.setBrush(QColor(col))
    p.drawPolygon(QPolygonF(pts))


def _draw_cloud(p: QPainter, cx: float, cy: float, w: float, h: float, col: QColor) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(col)
    p.drawEllipse(QPointF(cx, cy), w * 0.34, h * 0.44)
    p.drawEllipse(QPointF(cx - w * 0.28, cy + h * 0.12), w * 0.26, h * 0.34)
    p.drawEllipse(QPointF(cx + w * 0.28, cy + h * 0.10), w * 0.28, h * 0.36)
    p.drawRoundedRect(QRectF(cx - w * 0.48, cy + h * 0.08, w * 0.96, h * 0.38), h * 0.18, h * 0.18)


def _draw_bunting(
    p: QPainter,
    W: float,
    y: float,
    sag: float,
    cols: list[str],
    pen: QPen,
    n_flags: int = 14,
    flag_h: float = 52.0,
) -> None:
    rope = QPainterPath()
    rope.moveTo(0, y)
    rope.quadTo(W * 0.5, y + sag * 2.0, W, y)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(rope)
    for i in range(n_flags):
        t0 = (i + 0.12) / n_flags
        t1 = (i + 0.88) / n_flags
        tm = (t0 + t1) * 0.5
        p0 = rope.pointAtPercent(t0)
        p1 = rope.pointAtPercent(t1)
        pm = rope.pointAtPercent(tm)
        p.setBrush(QColor(cols[i % len(cols)]))
        p.drawPolygon(QPolygonF([p0, p1, QPointF(pm.x(), pm.y() + flag_h)]))


def _draw_potted_plant(
    p: QPainter,
    cx: float,
    sy: float,
    w: float,
    h: float,
    pot_col: QColor,
    leaf_col: QColor,
    pen: QPen,
    cactus: bool = False,
) -> None:
    pot_h = h * 0.40
    p.setPen(pen)
    p.setBrush(pot_col)
    p.drawPolygon(QPolygonF([
        QPointF(cx - w * 0.38, sy - pot_h),
        QPointF(cx + w * 0.38, sy - pot_h),
        QPointF(cx + w * 0.28, sy),
        QPointF(cx - w * 0.28, sy),
    ]))
    p.drawRoundedRect(QRectF(cx - w * 0.42, sy - pot_h - 8, w * 0.84, 14), 4, 4)
    p.setBrush(leaf_col)
    if cactus:
        p.drawRoundedRect(QRectF(cx - w * 0.16, sy - h, w * 0.32, h - pot_h + 4), 14, 14)
        p.drawRoundedRect(QRectF(cx - w * 0.38, sy - h * 0.78, w * 0.24, h * 0.30), 10, 10)
        p.drawRoundedRect(QRectF(cx + w * 0.14, sy - h * 0.84, w * 0.24, h * 0.32), 10, 10)
    else:
        for ang in (-48, -22, 0, 22, 48):
            p.save()
            p.translate(cx, sy - pot_h - 4)
            p.rotate(ang)
            p.drawEllipse(QPointF(0, -h * 0.32), w * 0.14, h * 0.32)
            p.restore()


def _draw_striped_awning(
    p: QPainter,
    x: float,
    y: float,
    w: float,
    h: float,
    c1: QColor,
    c2: QColor,
    pen: QPen,
    stripes: int = 6,
    scalloped: bool = True,
) -> None:
    sw = w / float(stripes)
    p.setPen(pen)
    for i in range(stripes):
        p.setBrush(c1 if i % 2 == 0 else c2)
        p.drawRect(QRectF(x + i * sw, y, sw + 0.8, h))
        if scalloped:
            p.drawPie(QRectF(x + i * sw, y + h - sw * 0.35, sw, sw * 0.70), 180 * 16, 180 * 16)


def _is_dark(hex_col: str) -> bool:
    c = QColor(hex_col)
    return (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) < 128.0


def _pick_green_decoy(rng: random.Random, pal: list[str]) -> QColor:
    greens = [c for c in pal if QColor(c).green() >= QColor(c).red() + 18]
    return QColor(rng.choice(greens)) if greens else QColor("#22C55E")


# ------------------------------------------------------------------ 1. shelf_shop
def _render_shelf_shop(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    dark = _is_dark(spec["bg_top"])
    pen = QPen(QColor("#140E0B" if dark else "#3B2820"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Subtle vertical wall paneling
    panel_col = QColor(255, 255, 255, 14) if dark else QColor(0, 0, 0, 14)
    p.setPen(QPen(panel_col, 3.0))
    for px in range(60, W - 40, 86):
        p.drawLine(px, 0, px, H)

    # Top ceiling hanging spotlights + warm shop fascia sign
    surf = QColor(spec["surface"])
    acc = QColor(spec["accent"])
    p.setPen(pen)
    p.setBrush(surf.darker(120))
    p.drawRect(QRectF(0, 0, W, 118))
    p.setBrush(acc)
    p.drawRoundedRect(QRectF(W * 0.18, 22, W * 0.64, 76), 18, 18)
    # Decorative light bulbs along sign header
    p.setPen(Qt.PenStyle.NoPen)
    for bx in range(int(W * 0.21), int(W * 0.79), 54):
        p.setBrush(QColor("#FEF08A"))
        p.drawEllipse(QPointF(bx, 60), 10, 10)
    for lx in (280, 810, 1340):
        _draw_glow(p, lx, 160, 260, "#FEF08A", 42 if dark else 28)

    shelf_ys = [460, 830, 1200, 1570, 1940, 2310, 2680]
    for si, sy in enumerate(shelf_ys):
        # Soft back-shelf recess shadow
        sh = QLinearGradient(0, sy - 90, 0, sy)
        sh.setColorAt(0.0, QColor(0, 0, 0, 0))
        sh.setColorAt(1.0, QColor(0, 0, 0, 62 if dark else 34))
        p.setPen(Qt.PenStyle.NoPen)
        p.fillRect(QRectF(42, sy - 90, W - 84, 90), sh)

        x = 64.0
        while x < W - 120:
            c1 = QColor(rng.choice(pal))
            c2 = QColor(rng.choice(pal))
            p.setPen(pen)
            # Inject occasional green decoy plant on every shelf
            if rng.random() < 0.14:
                pw = rng.uniform(76, 106)
                _draw_potted_plant(p, x + pw * 0.5, sy, pw, rng.uniform(135, 190),
                                   QColor("#C2410C"), _pick_green_decoy(rng, pal), pen, cactus=(rng.random() < 0.45))
                x += pw + rng.uniform(8, 18)
                continue

            if style == "vinyl":
                roll = rng.random()
                if roll < 0.48:
                    sw = rng.uniform(118, 154)
                    # Vinyl disc peeking out top
                    p.setBrush(QColor("#111827"))
                    p.drawEllipse(QPointF(x + sw * 0.54, sy - sw * 0.78), sw * 0.42, sw * 0.42)
                    p.setBrush(c2)
                    p.drawEllipse(QPointF(x + sw * 0.54, sy - sw * 0.78), sw * 0.16, sw * 0.16)
                    # Square album sleeve
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x, sy - sw, sw, sw), 6, 6)
                    p.setBrush(c2)
                    p.drawEllipse(QPointF(x + sw * 0.5, sy - sw * 0.5), sw * 0.24, sw * 0.24)
                    x += sw + rng.uniform(10, 20)
                elif roll < 0.78:
                    # Stack of colorful cassettes or LP spines
                    bx = x
                    for _ in range(rng.randint(4, 6)):
                        bw = rng.uniform(22, 32)
                        bh = rng.uniform(140, 205)
                        p.setBrush(QColor(rng.choice(pal)))
                        p.drawRect(QRectF(bx, sy - bh, bw, bh))
                        bx += bw + 3
                    x = bx + rng.uniform(8, 16)
                else:
                    # Vintage speaker / headphones
                    sw = rng.uniform(98, 128)
                    sh_b = rng.uniform(145, 188)
                    p.setBrush(QColor("#27272A"))
                    p.drawRoundedRect(QRectF(x, sy - sh_b, sw, sh_b), 10, 10)
                    p.setBrush(c1)
                    p.drawEllipse(QPointF(x + sw * 0.5, sy - sh_b * 0.34), sw * 0.32, sw * 0.32)
                    p.drawEllipse(QPointF(x + sw * 0.5, sy - sh_b * 0.74), sw * 0.20, sw * 0.20)
                    x += sw + rng.uniform(10, 18)

            elif style == "bottles":
                bw = rng.uniform(62, 98)
                bh = rng.uniform(135, 225)
                cx = x + bw * 0.5
                shape_kind = rng.choice(["round", "tall", "jar"])
                if shape_kind == "round":
                    p.setBrush(QColor("#92400E"))
                    p.drawRoundedRect(QRectF(cx - 12, sy - bh - 12, 24, 18), 4, 4)
                    p.setBrush(QColor(225, 245, 255, 175))
                    p.drawRect(QRectF(cx - 14, sy - bh + 2, 28, bh * 0.32))
                    p.setBrush(c1)
                    p.drawEllipse(QPointF(cx, sy - bw * 0.52), bw * 0.48, bw * 0.52)
                    p.setBrush(QColor("#FFFBEB"))
                    p.drawRoundedRect(QRectF(cx - bw * 0.28, sy - bw * 0.66, bw * 0.56, 26), 4, 4)
                elif shape_kind == "tall":
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x + 8, sy - bh * 0.72, bw - 16, bh * 0.72), 14, 14)
                    p.drawRoundedRect(QRectF(cx - 12, sy - bh, 24, bh * 0.34), 6, 6)
                    p.setBrush(c2)
                    p.drawRect(QRectF(x + 12, sy - bh * 0.48, bw - 24, 38))
                else:
                    p.setBrush(QColor(220, 248, 255, 165))
                    p.drawRoundedRect(QRectF(x + 4, sy - bh * 0.76, bw - 8, bh * 0.76), 16, 16)
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x + 12, sy - bh * 0.56, bw - 24, bh * 0.50), 10, 10)
                    p.setBrush(QColor("#D97706"))
                    p.drawRoundedRect(QRectF(x + 10, sy - bh * 0.84, bw - 20, 18), 6, 6)
                x += bw + rng.uniform(8, 16)

            elif style == "plants":
                pw = rng.uniform(82, 130)
                ph = rng.uniform(140, 230)
                pot_c = QColor(rng.choice(["#C2410C", "#EA580C", "#F59E0B", "#E2E8F0", "#F472B6", "#38BDF8"]))
                leaf_c = QColor(rng.choice(["#15803D", "#16A34A", "#22C55E", "#4ADE80", "#84CC16", "#0D9488"]))
                _draw_potted_plant(p, x + pw * 0.5, sy, pw, ph, pot_c, leaf_c, pen, cactus=(rng.random() < 0.38))
                x += pw + rng.uniform(8, 18)

            elif style == "sneakers":
                sw = rng.uniform(118, 152)
                if rng.random() < 0.56:
                    # Colorful high-top sneaker
                    sh_h = rng.uniform(76, 98)
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x + 6, sy - sh_h, sw * 0.52, sh_h - 14), 12, 12)
                    p.drawRoundedRect(QRectF(x + 6, sy - 46, sw - 12, 34), 14, 14)
                    p.setBrush(QColor("#FFFFFF"))
                    p.drawRoundedRect(QRectF(x + 4, sy - 18, sw - 8, 18), 6, 6)
                    p.setBrush(c2)
                    p.drawPolygon(QPolygonF([QPointF(x + 28, sy - 38), QPointF(x + sw * 0.65, sy - 50), QPointF(x + sw * 0.55, sy - 26)]))
                else:
                    # Stacked shoe boxes
                    bh = rng.uniform(54, 68)
                    for st in range(rng.randint(2, 3)):
                        p.setBrush(QColor(rng.choice(pal)))
                        p.drawRoundedRect(QRectF(x + st * 4, sy - (st + 1) * bh, sw - 8, bh), 6, 6)
                        p.setBrush(QColor("#FFFFFF"))
                        p.drawRect(QRectF(x + sw * 0.34, sy - (st + 1) * bh + 16, 36, 18))
                x += sw + rng.uniform(10, 20)

            elif style == "pottery":
                vw = rng.uniform(76, 122)
                vh = rng.uniform(120, 210)
                cx = x + vw * 0.5
                p.setBrush(c1)
                if rng.random() < 0.5:
                    # Amphora vase
                    p.drawEllipse(QPointF(cx, sy - vh * 0.38), vw * 0.44, vh * 0.40)
                    p.drawRoundedRect(QRectF(cx - vw * 0.18, sy - vh * 0.92, vw * 0.36, vh * 0.36), 8, 8)
                    p.setBrush(c2)
                    p.drawRect(QRectF(cx - vw * 0.38, sy - vh * 0.42, vw * 0.76, 18))
                else:
                    # Teapot or stacked bowls
                    p.drawEllipse(QPointF(cx, sy - vh * 0.34), vw * 0.44, vh * 0.34)
                    p.drawArc(QRectF(cx + vw * 0.25, sy - vh * 0.56, 36, 48), -90 * 16, 180 * 16)
                    p.setBrush(c2)
                    p.drawEllipse(QPointF(cx, sy - vh * 0.68), 14, 10)
                x += vw + rng.uniform(10, 18)

            elif style == "plushies":
                pw = rng.uniform(88, 124)
                ph = rng.uniform(110, 175)
                cx = x + pw * 0.5
                p.setBrush(c1)
                p.drawEllipse(QPointF(cx, sy - ph * 0.34), pw * 0.42, ph * 0.36)
                p.drawEllipse(QPointF(cx, sy - ph * 0.72), pw * 0.32, pw * 0.30)
                p.drawEllipse(QPointF(cx - pw * 0.24, sy - ph * 0.92), pw * 0.13, pw * 0.13)
                p.drawEllipse(QPointF(cx + pw * 0.24, sy - ph * 0.92), pw * 0.13, pw * 0.13)
                p.setBrush(QColor("#FFFBEB"))
                p.drawEllipse(QPointF(cx, sy - ph * 0.34), pw * 0.22, ph * 0.18)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#111827"))
                p.drawEllipse(QPointF(cx - 12, sy - ph * 0.74), 5, 5)
                p.drawEllipse(QPointF(cx + 12, sy - ph * 0.74), 5, 5)
                x += pw + rng.uniform(8, 16)

            elif style == "instruments":
                iw = rng.uniform(84, 122)
                ih = rng.uniform(155, 225)
                cx = x + iw * 0.5
                if rng.random() < 0.55:
                    # Mini ukulele / guitar standing on shelf
                    p.setBrush(c1)
                    p.drawEllipse(QPointF(cx, sy - ih * 0.24), iw * 0.40, ih * 0.24)
                    p.drawEllipse(QPointF(cx, sy - ih * 0.46), iw * 0.30, ih * 0.18)
                    p.setBrush(QColor("#78350F"))
                    p.drawRect(QRectF(cx - 8, sy - ih, 16, ih * 0.54))
                    p.setBrush(QColor("#1E293B"))
                    p.drawEllipse(QPointF(cx, sy - ih * 0.34), 12, 12)
                else:
                    # Drum & brass cymbal
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x + 8, sy - 96, iw - 16, 96), 10, 10)
                    p.setBrush(QColor("#FACC15"))
                    p.drawEllipse(QPointF(cx, sy - 96), iw * 0.42, 14)
                x += iw + rng.uniform(10, 20)

            elif style == "comics":
                if rng.random() < 0.52:
                    # Row of bright graphic comic covers / board game boxes
                    cw = rng.uniform(94, 134)
                    ch = rng.uniform(148, 210)
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x, sy - ch, cw, ch), 8, 8)
                    p.setBrush(c2)
                    p.drawRect(QRectF(x + 10, sy - ch + 14, cw - 20, 32))
                    _draw_star(p, x + cw * 0.5, sy - ch * 0.44, cw * 0.28, cw * 0.13, QColor("#FACC15"), pen)
                    x += cw + rng.uniform(8, 18)
                else:
                    # Chibi collectible figure box
                    fw = rng.uniform(86, 110)
                    fh = rng.uniform(135, 175)
                    cx = x + fw * 0.5
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x + 10, sy - fh * 0.48, fw - 20, fh * 0.48), 10, 10)
                    p.setBrush(c2)
                    p.drawRoundedRect(QRectF(x + 4, sy - fh, fw - 8, fh * 0.54), 18, 18)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#111827"))
                    p.drawEllipse(QPointF(cx - 14, sy - fh * 0.72), 6.5, 7.5)
                    p.drawEllipse(QPointF(cx + 14, sy - fh * 0.72), 6.5, 7.5)
                    x += fw + rng.uniform(8, 16)

            elif style == "antiques":
                aw = rng.uniform(88, 128)
                ah = rng.uniform(125, 200)
                cx = x + aw * 0.5
                ak = rng.choice(["clock", "camera", "globe"])
                if ak == "clock":
                    p.setBrush(QColor("#D97706"))
                    p.drawEllipse(QPointF(cx, sy - aw * 0.48), aw * 0.44, aw * 0.44)
                    p.setBrush(QColor("#FFFBEB"))
                    p.drawEllipse(QPointF(cx, sy - aw * 0.48), aw * 0.34, aw * 0.34)
                    p.drawLine(QPointF(cx, sy - aw * 0.48), QPointF(cx, sy - aw * 0.70))
                    p.drawLine(QPointF(cx, sy - aw * 0.48), QPointF(cx + 18, sy - aw * 0.44))
                elif ak == "camera":
                    p.setBrush(QColor("#334155"))
                    p.drawRoundedRect(QRectF(x + 6, sy - 86, aw - 12, 86), 10, 10)
                    p.setBrush(c1)
                    p.drawRect(QRectF(x + 6, sy - 64, aw - 12, 34))
                    p.setBrush(QColor("#0F172A"))
                    p.drawEllipse(QPointF(cx, sy - 44), 26, 26)
                    p.setBrush(QColor("#38BDF8"))
                    p.drawEllipse(QPointF(cx, sy - 44), 14, 14)
                else:
                    p.setBrush(QColor("#92400E"))
                    p.drawRoundedRect(QRectF(cx - 26, sy - 20, 52, 20), 6, 6)
                    p.setBrush(QColor("#0EA5E9"))
                    p.drawEllipse(QPointF(cx, sy - 76), 44, 44)
                    p.setBrush(_pick_green_decoy(rng, pal))
                    p.drawEllipse(QPointF(cx - 10, sy - 80), 18, 14)
                    p.drawEllipse(QPointF(cx + 14, sy - 64), 14, 11)
                x += aw + rng.uniform(10, 18)

            else:  # snacks
                sw = rng.uniform(76, 114)
                sh_h = rng.uniform(120, 195)
                sk = rng.choice(["bag", "cup", "box", "can"])
                if sk == "bag":
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x + 4, sy - sh_h, sw - 8, sh_h), 18, 18)
                    p.setBrush(c2)
                    p.drawEllipse(QPointF(x + sw * 0.5, sy - sh_h * 0.52), sw * 0.30, sw * 0.24)
                    p.setBrush(QColor("#FFFFFF"))
                    p.drawRect(QRectF(x + 12, sy - sh_h + 18, sw - 24, 16))
                elif sk == "cup":
                    p.setBrush(c1)
                    p.drawPolygon(QPolygonF([QPointF(x + 6, sy - 115), QPointF(x + sw - 6, sy - 115),
                                             QPointF(x + sw - 16, sy), QPointF(x + 16, sy)]))
                    p.setBrush(QColor("#FFFFFF"))
                    p.drawRect(QRectF(x + 14, sy - 84, sw - 28, 32))
                    p.setBrush(c2)
                    p.drawRoundedRect(QRectF(x + 2, sy - 128, sw - 4, 16), 6, 6)
                elif sk == "can":
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x + 14, sy - 108, sw - 28, 108), 12, 12)
                    p.setBrush(QColor("#E2E8F0"))
                    p.drawRect(QRectF(x + 16, sy - 114, sw - 32, 10))
                    p.setBrush(c2)
                    p.drawEllipse(QPointF(x + sw * 0.5, sy - 54), 18, 18)
                else:
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x + 4, sy - sh_h, sw - 8, sh_h), 6, 6)
                    p.setBrush(c2)
                    p.drawRoundedRect(QRectF(x + 14, sy - sh_h + 18, sw - 28, sh_h * 0.45), 6, 6)
                x += sw + rng.uniform(8, 16)

        # Solid wooden/metal shelf plank + price-tag strip
        p.setPen(pen)
        sg = QLinearGradient(0, sy, 0, sy + 38)
        sg.setColorAt(0.0, surf.lighter(120))
        sg.setColorAt(1.0, surf.darker(140))
        p.setBrush(sg)
        p.drawRect(QRectF(32, sy, W - 64, 36))
        # Tiny bright price tags clipped to shelf lip
        p.setPen(Qt.PenStyle.NoPen)
        for tx in range(110, W - 120, 230):
            p.setBrush(QColor("#FEF08A") if (tx + si) % 2 == 0 else QColor("#FFFFFF"))
            p.drawRect(QRectF(tx, sy + 6, 44, 22))

    # Left & right bookcase frame pillars
    p.setPen(pen)
    p.setBrush(surf.darker(125))
    p.drawRect(QRectF(0, 0, 42, H))
    p.drawRect(QRectF(W - 42, 0, 42, H))


# ------------------------------------------------------------------ 2. market_aisle
def _render_market_aisle(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    dark = _is_dark(spec["bg_top"])
    pen = QPen(QColor("#0F0D18"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Paving stone aisle grid
    p.setPen(QPen(QColor(255, 255, 255, 20) if dark else QColor(0, 0, 0, 18), 2.5))
    for gy in range(220, H, 74):
        p.drawLine(0, gy, W, gy)
    for gx in range(0, W, 108):
        p.drawLine(gx, 220, gx, H)

    # Top festive market entrance banner
    _draw_bunting(p, W, 86, 46, pal, pen, n_flags=15, flag_h=54)

    row_ys = [360, 840, 1320, 1800, 2280]
    for ry in row_ys:
        # 4 bustling street stalls per row
        for sx in (36, 422, 808, 1194):
            sw, sh = 368.0, 355.0
            c1 = QColor(rng.choice(pal))
            c2 = QColor("#FFFBEB" if rng.random() < 0.72 else rng.choice(pal))
            # Stall frame & shadowy booth interior
            p.setPen(pen)
            p.setBrush(QColor("#1F1B2E" if dark else "#3F2E26"))
            p.drawRoundedRect(QRectF(sx, ry, sw, sh), 10, 10)
            # Vertical hanging side shop banner
            p.setBrush(QColor(rng.choice(pal)))
            p.drawRoundedRect(QRectF(sx + sw - 46, ry + 78, 34, 112), 6, 6)
            # Wooden display counter
            p.setBrush(QColor(spec["surface"]))
            p.drawRect(QRectF(sx + 10, ry + 228, sw - 20, 118))
            p.setBrush(QColor(spec["surface"]).darker(125))
            p.drawRect(QRectF(sx + 10, ry + 228, sw - 20, 16))

            # Packed themed stall goods on the counter
            for k in range(5):
                gx = sx + 22 + k * 64
                gy = ry + 216
                gc = QColor(rng.choice(pal))
                p.setPen(pen)
                if style == "spices":
                    # Wooden bowl + heaped conical spice pyramid
                    p.setBrush(gc)
                    p.drawPolygon(QPolygonF([QPointF(gx + 2, gy), QPointF(gx + 54, gy), QPointF(gx + 28, gy - 54)]))
                    p.setBrush(QColor("#78350F"))
                    p.drawChord(QRectF(gx, gy - 16, 56, 36), 180 * 16, 180 * 16)
                elif style == "flowers":
                    # Metal bucket overflowing with blossoms & green stems
                    p.setBrush(QColor("#94A3B8"))
                    p.drawRect(QRectF(gx + 8, gy - 32, 40, 40))
                    p.setBrush(_pick_green_decoy(rng, pal))
                    p.drawEllipse(QPointF(gx + 28, gy - 44), 24, 16)
                    for fx, fy in ((gx + 16, gy - 54), (gx + 28, gy - 64), (gx + 40, gy - 52)):
                        p.setBrush(QColor(rng.choice(pal)))
                        p.drawEllipse(QPointF(fx, fy), 11, 11)
                elif style == "fruits":
                    # Tilted produce crate overflowing with round fruits/melons
                    p.setBrush(QColor("#B45309"))
                    p.drawRect(QRectF(gx + 2, gy - 26, 54, 34))
                    p.setBrush(gc)
                    for ox, oy in ((14, -30), (28, -36), (42, -30), (22, -46), (36, -46)):
                        p.drawEllipse(QPointF(gx + ox, gy + oy), 11, 10)
                elif style == "seafood":
                    # Crushed ice tray + colorful fish/crab
                    p.setBrush(QColor("#E0F2FE"))
                    p.drawRoundedRect(QRectF(gx + 2, gy - 24, 54, 30), 6, 6)
                    p.setBrush(gc)
                    p.drawEllipse(QPointF(gx + 26, gy - 30), 22, 11)
                    p.drawPolygon(QPolygonF([QPointF(gx + 44, gy - 30), QPointF(gx + 56, gy - 40), QPointF(gx + 56, gy - 20)]))
                elif style == "fabrics":
                    # Tall rolled bolts of patterned silk/cloth
                    p.setBrush(gc)
                    p.drawRoundedRect(QRectF(gx + 6, gy - 74, 42, 82), 10, 10)
                    p.setBrush(QColor("#FEF08A"))
                    p.drawRect(QRectF(gx + 6, gy - 46, 42, 12))
                    p.drawEllipse(QPointF(gx + 27, gy - 72), 20, 7)
                elif style == "masks":
                    # Ornate colorful festival mask on stand
                    p.setBrush(gc)
                    p.drawEllipse(QPointF(gx + 28, gy - 42), 22, 28)
                    p.setBrush(QColor("#FEF08A"))
                    p.drawEllipse(QPointF(gx + 20, gy - 46), 6, 5)
                    p.drawEllipse(QPointF(gx + 36, gy - 46), 6, 5)
                    p.setBrush(QColor(rng.choice(pal)))
                    p.drawPolygon(QPolygonF([QPointF(gx + 14, gy - 68), QPointF(gx + 28, gy - 84), QPointF(gx + 42, gy - 68)]))
                elif style == "antiques":
                    # Brass lamp / kettle / ornate vase
                    p.setBrush(QColor("#D97706") if k % 2 == 0 else gc)
                    p.drawEllipse(QPointF(gx + 28, gy - 24), 20, 22)
                    p.drawRoundedRect(QRectF(gx + 18, gy - 62, 20, 28), 6, 6)
                else:  # lanterns / street food
                    # Steaming bowl / bamboo steamer / lucky fan
                    p.setBrush(gc)
                    p.drawChord(QRectF(gx + 4, gy - 38, 48, 48), 180 * 16, 180 * 16)
                    p.setBrush(QColor("#FFFBEB"))
                    p.drawEllipse(QPointF(gx + 28, gy - 24), 22, 10)
                    p.setBrush(_pick_green_decoy(rng, pal))
                    p.drawEllipse(QPointF(gx + 22, gy - 28), 8, 6)

            # Striped scalloped stall awning on top
            _draw_striped_awning(p, sx - 6, ry - 4, sw + 12, 64, c1, c2, pen, stripes=6, scalloped=True)

        # Draped string of glowing lanterns across the aisle between stall rows
        p.setPen(QPen(QColor("#64748B"), 3.5))
        p.drawLine(0, ry - 46, W, ry - 46)
        for lx in range(74, W, 128):
            lc = QColor(rng.choice(pal))
            if dark:
                _draw_glow(p, lx, ry - 20, 56, lc, 100)
            p.setPen(pen)
            p.setBrush(lc)
            p.drawEllipse(QPointF(lx, ry - 20), 22, 27)
            p.setBrush(QColor("#1E293B"))
            p.drawRect(QRectF(lx - 10, ry - 49, 20, 7))
            p.drawRect(QRectF(lx - 8, ry + 5, 16, 6))


# ------------------------------------------------------------------ 3. nature_biome
def _render_nature_biome(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    dark = _is_dark(spec["bg_top"])
    pen = QPen(QColor("#0A1F14" if dark else "#1F2937"), 3.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]
    surf = QColor(spec["surface"])

    # Sun / Moon + Sky accents
    sun_x, sun_y = W * rng.uniform(0.24, 0.76), 240.0
    _draw_glow(p, sun_x, sun_y, 260, spec["accent"], 95)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#FEF9C3" if not dark else "#E0F2FE"))
    p.drawEllipse(QPointF(sun_x, sun_y), 86, 86)
    if style == "glacier":
        # Sweeping aurora ribbons across sky
        for ay, ac in ((170, "#4ADE80"), (260, "#2DD4BF"), (340, "#A855F7")):
            ap = QPainterPath()
            ap.moveTo(0, ay)
            ap.cubicTo(W * 0.3, ay - 90, W * 0.7, ay + 90, W, ay - 40)
            c_aur = QColor(ac)
            c_aur.setAlpha(125)
            p.setPen(QPen(c_aur, 42.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(ap)
    else:
        cloud_col = QColor(255, 255, 255, 70 if dark else 190)
        for cx, cy, cw in ((260, 180, 240), (1180, 260, 290), (680, 390, 220)):
            _draw_cloud(p, cx, cy, cw, 90, cloud_col)

    # 5 Layered organic rolling hills / ridges / mountain terraces
    hill_ys = [580, 1020, 1480, 1960, 2420]
    for hi, hy in enumerate(hill_ys):
        hp = QPainterPath()
        hp.moveTo(0, H)
        hp.lineTo(0, hy)
        if style in ("alpine", "glacier", "canyon"):
            # Dramatic jagged peaks / striated mesa steps
            segs = 6
            for s in range(segs):
                x0 = s * (W / segs)
                x1 = (s + 0.5) * (W / segs)
                x2 = (s + 1.0) * (W / segs)
                peak = rng.uniform(95, 210)
                if style == "canyon":
                    hp.lineTo(x0 + 40, hy - peak)
                    hp.lineTo(x2 - 40, hy - peak)
                    hp.lineTo(x2, hy + 20)
                else:
                    hp.lineTo(x1, hy - peak)
                    hp.lineTo(x2, hy + rng.uniform(-15, 25))
        else:
            hp.cubicTo(W * 0.28, hy - rng.uniform(90, 190), W * 0.68, hy + rng.uniform(50, 140), W, hy - rng.uniform(40, 130))
        hp.lineTo(W, H)
        hp.closeSubpath()
        hc = surf.lighter(135 - hi * 14) if hi < 3 else surf.darker(95 + hi * 8)
        p.setPen(pen)
        p.setBrush(hc)
        p.drawPath(hp)

        # Glowing lava river ribbon on volcano
        if style == "volcano" and hi in (1, 3):
            lp = QPainterPath()
            lp.moveTo(W * (0.2 + hi * 0.12), hy - 20)
            lp.cubicTo(W * 0.6, hy + 180, W * 0.25, hy + 340, W * 0.72, hy + 520)
            p.setPen(QPen(QColor("#F97316"), 46.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(lp)
            p.setPen(QPen(QColor("#FDE047"), 18.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawPath(lp)

    # Biome-specific dense flora, canopies, trunks & props
    if style == "bamboo":
        for _ in range(34):
            bx = rng.uniform(30, W - 30)
            bw = rng.uniform(22, 42)
            col = _pick_green_decoy(rng, pal)
            p.setPen(pen)
            p.setBrush(col)
            p.drawRect(QRectF(bx, 180, bw, H - 180))
            for ny in range(260, H, int(rng.uniform(130, 180))):
                p.drawLine(QPointF(bx - 4, ny), QPointF(bx + bw + 4, ny))
        for _ in range(110):
            lx, ly = rng.uniform(0, W), rng.uniform(220, H - 60)
            p.save()
            p.translate(lx, ly)
            p.rotate(rng.uniform(-65, 65))
            p.setPen(pen)
            p.setBrush(_pick_green_decoy(rng, pal))
            p.drawEllipse(QPointF(0, 0), rng.uniform(46, 88), rng.uniform(14, 24))
            p.restore()
    elif style == "mushrooms":
        for _ in range(52):
            mx, my = rng.uniform(70, W - 70), rng.uniform(620, H - 80)
            mr = rng.uniform(44, 108)
            mh = rng.uniform(65, 160)
            cap_col = QColor(rng.choice(pal))
            if dark:
                _draw_glow(p, mx, my - mh, mr * 1.4, cap_col, 72)
            p.setPen(pen)
            p.setBrush(QColor("#FEF3C7"))
            p.drawRoundedRect(QRectF(mx - mr * 0.24, my - mh, mr * 0.48, mh), 14, 14)
            p.setBrush(cap_col)
            p.drawChord(QRectF(mx - mr, my - mh - mr * 0.65, mr * 2, mr * 1.35), 0, 180 * 16)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#FFFBEB"))
            for sx_o, sy_o in ((-0.42, -0.25), (0.0, -0.42), (0.42, -0.22)):
                p.drawEllipse(QPointF(mx + mr * sx_o, my - mh + mr * sy_o), mr * 0.14, mr * 0.12)
    elif style in ("desert", "canyon"):
        for _ in range(44):
            cx, cy = rng.uniform(70, W - 70), rng.uniform(640, H - 60)
            ch = rng.uniform(120, 260)
            cw = rng.uniform(28, 48)
            p.setPen(pen)
            p.setBrush(_pick_green_decoy(rng, pal))
            p.drawRoundedRect(QRectF(cx - cw * 0.5, cy - ch, cw, ch), cw * 0.48, cw * 0.48)
            p.drawRoundedRect(QRectF(cx - cw * 1.35, cy - ch * 0.72, cw * 0.9, ch * 0.32), 14, 14)
            p.drawRoundedRect(QRectF(cx + cw * 0.45, cy - ch * 0.62, cw * 0.9, ch * 0.30), 14, 14)
            p.setBrush(QColor(rng.choice(["#EC4899", "#FACC15", "#F97316"])))
            p.drawEllipse(QPointF(cx, cy - ch), 12, 10)
    elif style == "cherry_blossom":
        # Sweeping dark branches + lush sakura blossom clouds
        for by in (520, 1060, 1620, 2180):
            p.setPen(QPen(QColor("#3E2723"), 28.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(-20, by), QPointF(W + 20, by + rng.uniform(-160, 160)))
        for _ in range(95):
            bx, by = rng.uniform(30, W - 30), rng.uniform(440, H - 80)
            br = rng.uniform(38, 86)
            p.setPen(pen)
            p.setBrush(QColor(rng.choice(["#FBCFE8", "#F9A8D4", "#F472B6", "#FFFFFF", "#4ADE80", "#86EFAC"])))
            p.drawEllipse(QPointF(bx, by), br, br * 0.78)
    else:
        # Dense layered forest/alpine/swamp/glacier/volcano trees & foliage clusters
        for _ in range(56):
            tx, ty = rng.uniform(50, W - 50), rng.uniform(580, H - 60)
            tr = rng.uniform(46, 98)
            th = rng.uniform(90, 185)
            p.setPen(pen)
            if style in ("alpine", "glacier"):
                p.setBrush(QColor("#5C3A21"))
                p.drawRect(QRectF(tx - 12, ty - 42, 24, 48))
                fc = _pick_green_decoy(rng, pal) if style == "alpine" else QColor(rng.choice(["#38BDF8", "#2DD4BF", "#10B981"]))
                p.setBrush(fc)
                for lv in range(3):
                    w_l = tr * (1.1 - lv * 0.24)
                    y_l = ty - 34 - lv * (th * 0.32)
                    p.drawPolygon(QPolygonF([QPointF(tx - w_l, y_l), QPointF(tx + w_l, y_l), QPointF(tx, y_l - th * 0.45)]))
            elif style == "swamp":
                # Lily pads & lotus blooms
                p.setBrush(_pick_green_decoy(rng, pal))
                p.drawPie(QRectF(tx - tr, ty - tr * 0.65, tr * 2, tr * 1.3), 25 * 16, 310 * 16)
                if rng.random() < 0.45:
                    p.setBrush(QColor(rng.choice(["#F472B6", "#FDE047", "#FFFFFF"])))
                    p.drawEllipse(QPointF(tx, ty - 6), 18, 13)
            else:
                p.setBrush(QColor("#5C3A21"))
                p.drawRect(QRectF(tx - 14, ty - th * 0.55, 28, th * 0.60))
                p.setBrush(QColor(rng.choice(pal)))
                p.drawEllipse(QPointF(tx, ty - th * 0.72), tr, tr * 0.80)
                p.drawEllipse(QPointF(tx - tr * 0.52, ty - th * 0.54), tr * 0.66, tr * 0.56)
                p.drawEllipse(QPointF(tx + tr * 0.52, ty - th * 0.54), tr * 0.66, tr * 0.56)

    # Foreground dense wildflowers, mossy boulders, ferns & cute sneaky green frogs!
    for _ in range(44):
        bx, by = rng.uniform(40, W - 40), rng.uniform(660, H - 50)
        br = rng.uniform(34, 72)
        p.setPen(pen)
        p.setBrush(_pick_green_decoy(rng, pal))
        p.drawChord(QRectF(bx - br, by - br * 0.72, br * 2, br * 1.44), 0, 180 * 16)
        p.drawChord(QRectF(bx - br * 0.55, by - br * 0.96, br * 1.1, br * 1.4), 0, 180 * 16)

    for _ in range(48):
        rx, ry = rng.uniform(50, W - 50), rng.uniform(700, H - 60)
        p.setPen(pen)
        p.setBrush(QColor(rng.choice(pal)))
        r = rng.uniform(14, 28)
        for k in range(5):
            ang = math.radians(k * 72)
            p.drawEllipse(QPointF(rx + math.cos(ang) * r * 0.7, ry + math.sin(ang) * r * 0.7), r * 0.55, r * 0.55)
        p.setBrush(QColor("#FEF08A"))
        p.drawEllipse(QPointF(rx, ry), r * 0.42, r * 0.42)

    for _ in range(18):
        fx, fy = rng.uniform(80, W - 80), rng.uniform(860, H - 140)
        p.setPen(pen)
        p.setBrush(_pick_green_decoy(rng, pal))
        p.drawEllipse(QPointF(fx, fy), 26, 20)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(fx - 9, fy - 14), 7, 7)
        p.drawEllipse(QPointF(fx + 9, fy - 14), 7, 7)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#111827"))
        p.drawEllipse(QPointF(fx - 9, fy - 14), 3.5, 3.5)
        p.drawEllipse(QPointF(fx + 9, fy - 14), 3.5, 3.5)


# ------------------------------------------------------------------ 4. beach_water
def _render_beach_water(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    pal = spec["palette"]
    style = spec["prop_style"]
    pen = QPen(QColor("#1E293B"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

    # Sky -> Ocean -> Shoreline Foam -> Golden Sand/Boardwalk
    g = QLinearGradient(0, 0, 0, H)
    g.setColorAt(0.0, QColor(spec["bg_top"]))
    g.setColorAt(0.18, QColor(spec["bg_bot"]))
    g.setColorAt(0.36, QColor(spec["bg_bot"]).lighter(115))
    g.setColorAt(0.40, QColor("#F0F9FF"))
    g.setColorAt(0.44, QColor(spec["surface"]))
    g.setColorAt(1.0, QColor(spec["surface"]).darker(118))
    p.fillRect(0, 0, W, H, g)

    # Sun + seagulls in top sky
    _draw_glow(p, W * 0.80, 150, 210, "#FEF08A", 125)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#FEF08A"))
    p.drawEllipse(QPointF(W * 0.80, 150), 68, 68)
    p.setPen(QPen(QColor("#FFFFFF"), 4.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    for bx, by in ((260, 150), (360, 190), (540, 130), (960, 180)):
        p.drawArc(QRectF(bx - 22, by, 22, 16), 0, 160 * 16)
        p.drawArc(QRectF(bx, by, 22, 16), 20 * 16, 160 * 16)

    # Shimmering ocean wave arcs + boats/sailboats
    p.setPen(QPen(QColor(255, 255, 255, 165), 5.5))
    for wy in (540, 690, 840, 1000):
        for wx in range(30, W, 210):
            p.drawArc(QRectF(wx + (wy % 90), wy, 150, 34), 0, 180 * 16)

    # Boardwalk planks if pier/harbor
    if style in ("pier", "harbor"):
        p.setPen(QPen(QColor(80, 45, 20, 90), 4.0))
        for py in range(1260, H, 62):
            p.drawLine(0, py, W, py)

    # Sailboats / kayaks / buoys in the water band
    n_boats = 18 if style in ("sailing", "harbor") else 7
    for _ in range(n_boats):
        bx = rng.uniform(80, W - 80)
        by = rng.uniform(540, 1080)
        sc = rng.uniform(0.75, 1.35)
        p.setPen(pen)
        p.setBrush(QColor("#FFFFFF"))
        p.drawPolygon(QPolygonF([QPointF(bx - 42 * sc, by), QPointF(bx + 42 * sc, by),
                                 QPointF(bx + 26 * sc, by + 24 * sc), QPointF(bx - 26 * sc, by + 24 * sc)]))
        p.setBrush(QColor(rng.choice(pal)))
        p.drawPolygon(QPolygonF([QPointF(bx, by - 72 * sc), QPointF(bx, by - 4), QPointF(bx + 44 * sc, by - 4)]))
        p.setBrush(QColor(rng.choice(pal)))
        p.drawPolygon(QPolygonF([QPointF(bx - 4, by - 58 * sc), QPointF(bx - 4, by - 4), QPointF(bx - 34 * sc, by - 4)]))

    # Waterslides for waterpark
    if style == "waterpark":
        for si, sc_hex in enumerate(pal[:4]):
            sp = QPainterPath()
            sp.moveTo(120 + si * 380, 440)
            sp.cubicTo(40 + si * 380, 1020, 420 + si * 320, 1480, 180 + si * 350, 2160)
            p.setPen(QPen(QColor("#1E293B"), 62.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(sp)
            p.setPen(QPen(QColor(sc_hex), 50.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawPath(sp)

    # Beach towels, surfboards, tidepools & beach balls
    for _ in range(36):
        tx, ty = rng.uniform(60, W - 150), rng.uniform(1260, H - 180)
        p.save()
        p.translate(tx, ty)
        p.rotate(rng.uniform(-22, 22))
        p.setPen(pen)
        if style == "surf":
            p.setBrush(QColor(rng.choice(pal)))
            p.drawEllipse(QPointF(0, 0), 34, 96)
            p.setBrush(QColor("#FFFFFF"))
            p.drawRect(QRectF(-6, -86, 12, 172))
        elif style == "tidepool":
            p.setBrush(QColor("#0E7490"))
            p.drawEllipse(QPointF(0, 0), rng.uniform(55, 95), rng.uniform(40, 72))
            _draw_star(p, 0, 0, 26, 11, rng.choice(pal), pen)
        elif style == "waterpark":
            # Inflatable pool ring floaties (including green dino-colored rings!)
            p.setBrush(QColor(rng.choice(pal)))
            p.drawEllipse(QPointF(0, 0), 52, 52)
            p.setBrush(QColor(spec["surface"]))
            p.drawEllipse(QPointF(0, 0), 22, 22)
        else:
            tw, th = rng.uniform(86, 126), rng.uniform(140, 195)
            p.setBrush(QColor(rng.choice(pal)))
            p.drawRoundedRect(QRectF(0, 0, tw, th), 10, 10)
            p.setBrush(QColor("#FFFFFF"))
            p.drawRect(QRectF(0, 28, tw, 18))
            p.drawRect(QRectF(0, th - 46, tw, 18))
        p.restore()

    # Colorful beach balls, shells, starfish & sea turtles
    for _ in range(38):
        bx, by = rng.uniform(60, W - 60), rng.uniform(1220, H - 100)
        r = rng.uniform(22, 44)
        p.setPen(pen)
        if rng.random() < 0.25:
            # Cute green sea turtle decoy!
            tc = _pick_green_decoy(rng, pal)
            p.setBrush(tc)
            p.drawEllipse(QPointF(bx - 22, by - 14), 12, 8)
            p.drawEllipse(QPointF(bx + 22, by - 14), 12, 8)
            p.drawEllipse(QPointF(bx, by - 26), 11, 11)
            p.drawEllipse(QPointF(bx, by), 22, 26)
        else:
            p.setBrush(QColor(rng.choice(pal)))
            p.drawEllipse(QPointF(bx, by), r, r)
            p.setBrush(QColor("#FFFFFF"))
            p.drawEllipse(QPointF(bx, by), r * 0.36, r * 0.36)

    # Overhead striped beach umbrellas with drop shadows
    for _ in range(28):
        ux, uy = rng.uniform(100, W - 100), rng.uniform(1280, H - 160)
        ur = rng.uniform(76, 124)
        c1 = QColor(rng.choice(pal))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(30, 20, 10, 68))
        p.drawEllipse(QPointF(ux + 16, uy + 20), ur, ur)
        p.setPen(pen)
        for k in range(8):
            p.setBrush(c1 if k % 2 == 0 else QColor("#FFFFFF"))
            p.drawPie(QRectF(ux - ur, uy - ur, ur * 2, ur * 2), k * 45 * 16, 45 * 16)
        p.setBrush(QColor("#FDE047"))
        p.drawEllipse(QPointF(ux, uy), 10, 10)

    # Lush palm fronds framing left & right edges (great green camouflage!)
    for side_x, base_ang in ((0, -20), (W, 200)):
        for fy in (1160, 1780, 2420):
            for da in (-32, -10, 12, 34):
                p.save()
                p.translate(side_x, fy)
                p.rotate(base_ang + da)
                p.setPen(pen)
                p.setBrush(_pick_green_decoy(rng, pal))
                p.drawEllipse(QPointF(105, 0), 118, 30)
                p.restore()


# ------------------------------------------------------------------ 5. arcade_tech
def _render_arcade_tech(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    style = spec["prop_style"]
    surf = QColor(spec["surface"])

    # Ambient neon wall blooms
    for nx, ny, col_i in ((320, 480, 0), (1280, 1120, 1), (360, 1880, 2), (1240, 2440, 3)):
        _draw_glow(p, nx, ny, 380, pal[col_i % len(pal)], 45)

    # Synthwave / Cyber Grid wall
    grid_col = QColor(spec["accent"])
    grid_col.setAlpha(28)
    p.setPen(QPen(grid_col, 2.0))
    for gx in range(0, W, 90):
        p.drawLine(gx, 0, gx, H)
    for gy in range(0, H, 90):
        p.drawLine(0, gy, W, gy)

    # Top glowing neon marquee header (Outrun sun / neon badges)
    if style == "synthwave":
        _draw_glow(p, W * 0.5, 175, 220, "#EC4899", 95)
        sg = QLinearGradient(0, 75, 0, 275)
        sg.setColorAt(0.0, QColor("#FDE047"))
        sg.setColorAt(0.55, QColor("#F97316"))
        sg.setColorAt(1.0, QColor("#EC4899"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(sg)
        p.drawEllipse(QPointF(W * 0.5, 175), 110, 110)
        p.setBrush(QColor(spec["bg_top"]))
        for sy_cut in (175, 198, 220, 240, 258):
            p.drawRect(QRectF(W * 0.5 - 120, sy_cut, 240, 7))
    else:
        for mx, mc in ((280, pal[0]), (810, pal[1]), (1340, pal[2])):
            p.setPen(QPen(QColor(mc), 5.0))
            p.setBrush(surf.darker(140))
            p.drawRoundedRect(QRectF(mx - 190, 56, 380, 96), 18, 18)
            p.setPen(Qt.PenStyle.NoPen)
            for dot in range(6):
                p.setBrush(QColor(pal[(dot + int(mx)) % len(pal)]))
                p.drawEllipse(QPointF(mx - 135 + dot * 54, 104), 14, 14)

    # 5 stacked glowing tech/arcade rows
    row_ys = [640, 1155, 1670, 2185, 2700]
    for ri, ry in enumerate(row_ys):
        x = 34.0
        while x < W - 210:
            rem = (W - 34.0) - x
            neon = QColor(rng.choice(pal))
            neon2 = QColor(rng.choice(pal))

            if style == "claw_palace" or (style in ("retro_crt", "cyberpunk") and rng.random() < 0.25):
                cw = min(rem, rng.uniform(250, 295))
                ch = rng.uniform(370, 405)
                y0 = ry - ch
                p.setPen(QPen(neon, 5.0))
                p.setBrush(surf)
                p.drawRoundedRect(QRectF(x, y0, cw, ch), 14, 14)
                p.setBrush(neon)
                p.drawRect(QRectF(x + 8, y0 + 8, cw - 16, 40))
                gx0, gy0, gw, gh = x + 14, y0 + 56, cw - 28, ch * 0.56
                p.setPen(QPen(QColor("#38BDF8"), 3.0))
                p.setBrush(QColor(8, 12, 32, 220))
                p.drawRect(QRectF(gx0, gy0, gw, gh))
                # Claw + piled plushies/aliens
                cx_claw = gx0 + rng.uniform(gw * 0.25, gw * 0.75)
                p.setPen(QPen(QColor("#CBD5E1"), 3.5))
                p.drawLine(QPointF(cx_claw, gy0 + 6), QPointF(cx_claw, gy0 + 62))
                for _ in range(14):
                    px_c = rng.uniform(gx0 + 22, gx0 + gw - 22)
                    py_c = rng.uniform(gy0 + gh * 0.50, gy0 + gh - 16)
                    p.setPen(QPen(QColor("#090A14"), 2.5))
                    p.setBrush(QColor(rng.choice(pal)))
                    p.drawEllipse(QPointF(px_c, py_c), 18, 17)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#0F172A"))
                    p.drawEllipse(QPointF(px_c - 5, py_c - 2), 3, 3)
                    p.drawEllipse(QPointF(px_c + 5, py_c - 2), 3, 3)
                x += cw + rng.uniform(14, 22)

            elif style == "server_room":
                cw, ch = rng.uniform(180, 230), rng.uniform(375, 415)
                y0 = ry - ch
                p.setPen(QPen(neon, 4.0))
                p.setBrush(QColor("#0B1320"))
                p.drawRoundedRect(QRectF(x, y0, cw, ch), 8, 8)
                for by in range(int(y0 + 18), int(ry - 34), 38):
                    p.setPen(QPen(QColor("#1E293B"), 2.0))
                    p.setBrush(QColor("#111C2E"))
                    p.drawRect(QRectF(x + 12, by, cw - 24, 28))
                    p.setPen(Qt.PenStyle.NoPen)
                    for led in range(5):
                        p.setBrush(QColor(rng.choice(pal)))
                        p.drawEllipse(QPointF(x + 26 + led * 22, by + 14), 5, 5)
                    p.setBrush(neon2)
                    p.drawRect(QRectF(x + cw - 52, by + 8, 28, 12))
                x += cw + rng.uniform(12, 20)

            elif style == "robot_lab":
                cw, ch = rng.uniform(210, 260), rng.uniform(365, 400)
                y0 = ry - ch
                p.setPen(QPen(neon, 4.5))
                p.setBrush(surf)
                p.drawRoundedRect(QRectF(x, y0, cw, ch), 12, 12)
                # Glowing green slime / robot containment cylinder
                cx = x + cw * 0.5
                p.setBrush(QColor(15, 30, 50, 210))
                p.drawRoundedRect(QRectF(x + 22, y0 + 24, cw - 44, ch * 0.62), 26, 26)
                p.setBrush(_pick_green_decoy(rng, pal) if rng.random() < 0.45 else neon2)
                p.drawRoundedRect(QRectF(cx - 42, y0 + 125, 84, 96), 14, 14)
                p.drawRoundedRect(QRectF(cx - 32, y0 + 68, 64, 52), 14, 14)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#FEF08A"))
                p.drawEllipse(QPointF(cx - 14, y0 + 94), 8, 8)
                p.drawEllipse(QPointF(cx + 14, y0 + 94), 8, 8)
                # Workbench dials below
                for bi in range(4):
                    p.setBrush(QColor(rng.choice(pal)))
                    p.drawEllipse(QPointF(x + 42 + bi * 46, ry - 48), 12, 12)
                x += cw + rng.uniform(14, 22)

            elif style == "pinball":
                cw, ch = rng.uniform(225, 270), rng.uniform(375, 405)
                y0 = ry - ch
                p.setPen(QPen(neon, 5.0))
                p.setBrush(surf)
                p.drawRoundedRect(QRectF(x, y0, cw, 115), 10, 10)
                p.setBrush(neon)
                p.drawRect(QRectF(x + 14, y0 + 14, cw - 28, 86))
                # Slanted glowing playfield
                p.setBrush(QColor("#110A2E"))
                p.drawPolygon(QPolygonF([QPointF(x + 14, y0 + 122), QPointF(x + cw - 14, y0 + 122),
                                         QPointF(x + cw - 2, ry - 12), QPointF(x + 2, ry - 12)]))
                for _ in range(7):
                    p.setBrush(QColor(rng.choice(pal)))
                    p.drawEllipse(QPointF(rng.uniform(x + 40, x + cw - 40), rng.uniform(y0 + 150, ry - 75)), 18, 18)
                # Flippers
                p.setPen(QPen(QColor("#FEF08A"), 9.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(x + 44, ry - 52), QPointF(x + cw * 0.45, ry - 32))
                p.drawLine(QPointF(x + cw - 44, ry - 52), QPointF(x + cw * 0.55, ry - 32))
                x += cw + rng.uniform(14, 22)

            elif style == "vr_pod":
                cw, ch = rng.uniform(230, 280), rng.uniform(360, 400)
                y0 = ry - ch
                cx, cy = x + cw * 0.5, y0 + ch * 0.48
                # Hexagonal neon VR chamber
                pts = [QPointF(cx + math.cos(math.radians(a)) * cw * 0.46, cy + math.sin(math.radians(a)) * ch * 0.44)
                       for a in range(30, 390, 60)]
                p.setPen(QPen(neon, 5.5))
                p.setBrush(surf)
                p.drawPolygon(QPolygonF(pts))
                p.setPen(QPen(neon2, 3.5))
                p.setBrush(QColor("#081426"))
                p.drawEllipse(QPointF(cx, cy), cw * 0.30, cw * 0.30)
                _draw_star(p, cx, cy, cw * 0.22, cw * 0.10, rng.choice(pal))
                x += cw + rng.uniform(14, 22)

            else:  # retro_crt, cyberpunk, synthwave arcade cabinets & vending units
                cw = min(rem, rng.uniform(195, 240))
                ch = rng.uniform(355, 400)
                y0 = ry - ch
                p.setPen(QPen(neon, 5.0))
                p.setBrush(surf)
                p.drawRoundedRect(QRectF(x, y0, cw, ch), 12, 12)
                p.setBrush(neon)
                p.drawRoundedRect(QRectF(x + 10, y0 + 10, cw - 20, 42), 6, 6)
                # CRT screen or vending display window
                sx0, sy0, sw, sh_s = x + 16, y0 + 62, cw - 32, 152
                p.setPen(QPen(neon2, 3.0))
                p.setBrush(QColor("#060B1A"))
                p.drawRoundedRect(QRectF(sx0, sy0, sw, sh_s), 10, 10)
                p.setPen(Qt.PenStyle.NoPen)
                for row_i in range(3):
                    p.setBrush(QColor(pal[(row_i + ri) % len(pal)]))
                    for col_i in range(4):
                        p.drawRect(QRectF(sx0 + 14 + col_i * ((sw - 28) / 3.8), sy0 + 16 + row_i * 38, 22, 16))
                # Control deck + joystick
                dy = sy0 + sh_s + 14
                p.setPen(QPen(neon2, 3.0))
                p.setBrush(surf.lighter(130))
                p.drawRect(QRectF(x + 12, dy, cw - 24, 42))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(neon)
                p.drawEllipse(QPointF(x + 48, dy + 20), 11, 11)
                for bi in range(3):
                    p.setBrush(QColor(pal[(bi + 2) % len(pal)]))
                    p.drawEllipse(QPointF(x + 92 + bi * 26, dy + 20), 8, 8)
                x += cw + rng.uniform(14, 22)

        # Glowing LED aisle bar
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#0A081C"))
        p.drawRect(QRectF(0, ry, W, 32))
        p.setPen(QPen(QColor(pal[ri % len(pal)]), 5.5))
        p.drawLine(0, ry + 3, W, ry + 3)


# ------------------------------------------------------------------ 6. bakery_food
def _render_bakery_food(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    dark = _is_dark(spec["bg_top"])
    pen = QPen(QColor("#3D231A" if not dark else "#140B08"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Crisp kitchen tile or striped wallpaper background
    p.setPen(Qt.PenStyle.NoPen)
    stripe_c = QColor(255, 255, 255, 58 if not dark else 14)
    for sx in range(0, W, 92):
        p.setBrush(stripe_c)
        p.drawRect(QRectF(sx, 0, 46, H))

    # Scalloped awning across top
    _draw_striped_awning(p, 0, 0, W, 74, QColor(spec["accent"]), QColor("#FFFBEB"), pen, stripes=14, scalloped=True)

    shelf_ys = [360, 660, 960, 1260, 1560, 1860, 2160, 2460, 2760]
    surf = QColor(spec["surface"])
    for sy in shelf_ys:
        # Warm soft recess shadow behind every display tier
        sh = QLinearGradient(0, sy - 76, 0, sy)
        sh.setColorAt(0.0, QColor(0, 0, 0, 0))
        sh.setColorAt(1.0, QColor(90, 45, 30, 42 if not dark else 75))
        p.setPen(Qt.PenStyle.NoPen)
        p.fillRect(QRectF(24, sy - 76, W - 48, 76), sh)

        x = 46.0
        while x < W - 115:
            c1 = QColor(rng.choice(pal))
            c2 = QColor(rng.choice(pal))
            p.setPen(pen)

            if style == "sushi":
                sw = rng.uniform(102, 134)
                cx = x + sw * 0.5
                roll_s = rng.random()
                if roll_s < 0.24:
                    # Tall sake carafe / soy sauce bottle + matcha teacup (great vertical height & green decoy!)
                    p.setBrush(c1)
                    p.drawEllipse(QPointF(x + 32, sy - 46), 26, 46)
                    p.drawRoundedRect(QRectF(x + 20, sy - 148, 24, 68), 8, 8)
                    p.setBrush(QColor("#FFFBEB"))
                    p.drawRect(QRectF(x + 18, sy - 64, 28, 30))
                    p.setBrush(_pick_green_decoy(rng, pal))
                    p.drawRoundedRect(QRectF(x + 68, sy - 72, 36, 72), 8, 8)
                else:
                    # Wooden sushi geta plate + clear glass dome / tiered rolls!
                    p.setBrush(QColor("#D6A77A"))
                    p.drawRoundedRect(QRectF(x + 4, sy - 24, sw - 8, 24), 5, 5)
                    if roll_s < 0.62:
                        # Stacked pyramid of 3 maki sushi rolls with nori wrap & wasabi dollop!
                        for ox, oy in ((-sw * 0.22, -52), (sw * 0.22, -52), (0.0, -96)):
                            p.setBrush(QColor("#14532D"))
                            p.drawEllipse(QPointF(cx + ox, sy + oy), 24, 26)
                            p.setBrush(QColor("#FFFFFF"))
                            p.drawEllipse(QPointF(cx + ox, sy + oy), 17, 19)
                            p.setBrush(c1 if oy == -52 else c2)
                            p.drawEllipse(QPointF(cx + ox, sy + oy), 9, 10)
                    else:
                        # Translucent sushi dome cover + nigiri & green wasabi mound
                        p.setBrush(QColor(224, 246, 255, 110))
                        p.drawChord(QRectF(x + 6, sy - 154, sw - 12, 190), 0, 180 * 16)
                        p.setBrush(QColor("#FFFFFF"))
                        p.drawRoundedRect(QRectF(x + 16, sy - 62, sw - 32, 36), 14, 14)
                        p.setBrush(c1)
                        p.drawRoundedRect(QRectF(x + 10, sy - 86, sw - 20, 32), 14, 14)
                        p.setBrush(_pick_green_decoy(rng, pal))
                        p.drawEllipse(QPointF(x + sw - 20, sy - 34), 12, 9)
                x += sw + rng.uniform(8, 18)

            elif style == "ramen":
                bw = rng.uniform(118, 152)
                cx = x + bw * 0.5
                # Ceramic ramen bowl
                p.setBrush(c1)
                p.drawChord(QRectF(x + 4, sy - 110, bw - 8, 110), 180 * 16, 180 * 16)
                p.setBrush(QColor("#FDE68A"))
                p.drawEllipse(QPointF(cx, sy - 56), bw * 0.44, 18)
                # Egg half, naruto swirl, green scallions & chopsticks
                p.setBrush(QColor("#FFFFFF"))
                p.drawEllipse(QPointF(cx - 22, sy - 64), 16, 12)
                p.setBrush(QColor("#F59E0B"))
                p.drawEllipse(QPointF(cx - 22, sy - 64), 8, 6)
                p.setBrush(_pick_green_decoy(rng, pal))
                for ox in (6, 18, 28):
                    p.drawEllipse(QPointF(cx + ox, sy - 62), 8, 6)
                p.setPen(QPen(QColor("#D97706"), 5.0))
                p.drawLine(QPointF(cx - 10, sy - 70), QPointF(cx + 42, sy - 122))
                p.drawLine(QPointF(cx + 4, sy - 70), QPointF(cx + 56, sy - 118))
                x += bw + rng.uniform(10, 20)

            elif style == "gelato":
                gw = rng.uniform(76, 102)
                cx = x + gw * 0.5
                # Waffle cone + 2-3 stacked colorful gelato scoops (incl. mint green!)
                p.setBrush(QColor("#D97706"))
                p.drawPolygon(QPolygonF([QPointF(cx - 26, sy - 76), QPointF(cx + 26, sy - 76), QPointF(cx, sy)]))
                n_scoops = rng.randint(2, 3)
                for si_sc in range(n_scoops):
                    p.setBrush(QColor(rng.choice(pal)))
                    p.drawEllipse(QPointF(cx, sy - 92 - si_sc * 36), 30 - si_sc * 3, 26)
                p.setBrush(QColor("#EF4444"))
                p.drawEllipse(QPointF(cx, sy - 92 - n_scoops * 36 + 6), 9, 9)
                x += gw + rng.uniform(8, 16)

            elif style == "tacos":
                tw = rng.uniform(104, 138)
                cx = x + tw * 0.5
                # Crunchy taco shell packed with lettuce, tomatoes & cheese
                p.setBrush(_pick_green_decoy(rng, pal))
                for ox in (-28, -8, 12, 28):
                    p.drawEllipse(QPointF(cx + ox, sy - 58), 16, 14)
                p.setBrush(QColor("#EF4444"))
                p.drawEllipse(QPointF(cx - 14, sy - 64), 10, 10)
                p.drawEllipse(QPointF(cx + 18, sy - 62), 10, 10)
                p.setBrush(QColor("#FACC15"))
                p.drawChord(QRectF(x + 8, sy - 106, tw - 16, 106), 0, 180 * 16)
                x += tw + rng.uniform(10, 18)

            elif style == "dimsum":
                dw = rng.uniform(102, 136)
                cx = x + dw * 0.5
                # Stacked round bamboo steamer baskets + fluffy dumplings
                n_st = rng.randint(1, 2)
                for st in range(n_st):
                    by = sy - st * 54
                    p.setBrush(QColor("#D6A77A"))
                    p.drawRoundedRect(QRectF(x + 6, by - 46, dw - 12, 46), 8, 8)
                top_y = sy - n_st * 54
                for ox in (-24, 0, 24):
                    p.setBrush(QColor("#FFFBEB") if rng.random() < 0.7 else _pick_green_decoy(rng, pal))
                    p.drawEllipse(QPointF(cx + ox, top_y - 12), 18, 16)
                x += dw + rng.uniform(10, 18)

            elif style == "coffee_bar":
                mw = rng.uniform(86, 114)
                cx = x + mw * 0.5
                # Latte/Matcha mug with handle & heart foam
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(c1, 8.0))
                p.drawArc(QRectF(x + mw - 30, sy - 76, 30, 44), -90 * 16, 180 * 16)
                p.setPen(pen)
                p.setBrush(c1)
                p.drawRoundedRect(QRectF(x + 10, sy - 92, mw - 30, 92), 14, 14)
                p.setBrush(_pick_green_decoy(rng, pal) if rng.random() < 0.4 else QColor("#FFFBEB"))
                p.drawEllipse(QPointF(x + 10 + (mw - 30) * 0.5, sy - 92), (mw - 30) * 0.46, 12)
                x += mw + rng.uniform(10, 18)

            elif style == "pizza":
                pr = rng.uniform(44, 58)
                cx, cy = x + pr + 6, sy - pr
                p.setBrush(QColor("#D97706"))
                p.drawEllipse(QPointF(cx, cy), pr, pr)
                p.setBrush(QColor("#FDE047"))
                p.drawEllipse(QPointF(cx, cy), pr * 0.84, pr * 0.84)
                for _ in range(7):
                    ang = rng.uniform(0, math.tau)
                    rr = rng.uniform(6, pr * 0.62)
                    p.setBrush(QColor("#EF4444") if rng.random() < 0.6 else _pick_green_decoy(rng, pal))
                    p.drawEllipse(QPointF(cx + math.cos(ang) * rr, cy + math.sin(ang) * rr), 8, 7)
                x += pr * 2 + rng.uniform(12, 22)

            elif style == "candy_store":
                if rng.random() < 0.52:
                    # Giant swirled lollipop
                    lr = rng.uniform(34, 46)
                    cx = x + lr + 6
                    p.setBrush(QColor("#FFFFFF"))
                    p.drawRect(QRectF(cx - 4, sy - 110, 8, 110))
                    p.setBrush(c1)
                    p.drawEllipse(QPointF(cx, sy - 118), lr, lr)
                    p.setBrush(c2)
                    p.drawEllipse(QPointF(cx, sy - 118), lr * 0.64, lr * 0.64)
                    p.setBrush(QColor("#FFFFFF"))
                    p.drawEllipse(QPointF(cx, sy - 118), lr * 0.30, lr * 0.30)
                    x += lr * 2 + rng.uniform(10, 18)
                else:
                    # Glass gumball jar
                    jw, jh = rng.uniform(86, 110), rng.uniform(118, 152)
                    p.setBrush(QColor(225, 248, 255, 160))
                    p.drawRoundedRect(QRectF(x + 4, sy - jh, jw - 8, jh), 20, 20)
                    for _ in range(14):
                        p.setBrush(QColor(rng.choice(pal)))
                        p.drawEllipse(QPointF(rng.uniform(x + 18, x + jw - 18), rng.uniform(sy - jh + 24, sy - 14)), 10, 10)
                    p.setBrush(c1)
                    p.drawRoundedRect(QRectF(x + 12, sy - jh - 14, jw - 24, 16), 6, 6)
                    x += jw + rng.uniform(8, 16)

            else:  # pastries (cupcakes, macarons, donuts, cake slices)
                pw = rng.uniform(76, 102)
                cx = x + pw * 0.5
                pk = rng.choice(["cupcake", "macaron", "donut"])
                if pk == "cupcake":
                    p.setBrush(c2)
                    p.drawPolygon(QPolygonF([QPointF(x + 8, sy - 50), QPointF(x + pw - 8, sy - 50),
                                             QPointF(x + pw - 18, sy), QPointF(x + 18, sy)]))
                    p.setBrush(c1)
                    p.drawEllipse(QPointF(cx, sy - 62), pw * 0.44, 22)
                    p.drawEllipse(QPointF(cx, sy - 84), pw * 0.30, 18)
                    p.setBrush(QColor("#EF4444"))
                    p.drawEllipse(QPointF(cx, sy - 104), 9, 9)
                elif pk == "macaron":
                    for st in range(rng.randint(3, 4)):
                        mc = QColor(rng.choice(pal))
                        my = sy - 14 - st * 28
                        p.setBrush(mc)
                        p.drawRoundedRect(QRectF(cx - 32, my - 10, 64, 13), 6, 6)
                        p.setBrush(QColor("#FFFBEB"))
                        p.drawRect(QRectF(cx - 30, my + 2, 60, 6))
                        p.setBrush(mc)
                        p.drawRoundedRect(QRectF(cx - 32, my + 7, 64, 11), 5, 5)
                else:
                    dr = pw * 0.44
                    p.setBrush(QColor("#EAB36B"))
                    p.drawEllipse(QPointF(cx, sy - dr), dr, dr)
                    p.setBrush(c1)
                    p.drawEllipse(QPointF(cx, sy - dr - 2), dr * 0.84, dr * 0.80)
                    p.setBrush(QColor(spec["bg_bot"]))
                    p.drawEllipse(QPointF(cx, sy - dr), dr * 0.30, dr * 0.30)
                x += pw + rng.uniform(8, 16)

        # Counter shelf plank + lace/marble lip
        p.setPen(pen)
        sg = QLinearGradient(0, sy, 0, sy + 32)
        sg.setColorAt(0.0, surf.lighter(122))
        sg.setColorAt(1.0, surf.darker(120))
        p.setBrush(sg)
        p.drawRoundedRect(QRectF(20, sy, W - 40, 30), 8, 8)

    # Festive bunting across upper & mid bakery
    for by in (126, 792, 1782):
        _draw_bunting(p, W, by, 34, pal, pen, n_flags=15, flag_h=48)


# ------------------------------------------------------------------ 7. library_castle
def _render_library_castle(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    surf = QColor(spec["surface"])
    pen = QPen(QColor("#0F0A07"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Stone ashlar or carved wood wall lines
    p.setPen(QPen(QColor(255, 255, 255, 16), 2.5))
    for gy in range(0, H, 88):
        p.drawLine(48, gy, W - 48, gy)

    # Grand gothic pointed archways behind each bay
    for bay_y in (460, 1280, 2100):
        for ax in (320, 810, 1300):
            arch = QPainterPath()
            arch.moveTo(ax - 195, bay_y + 380)
            arch.lineTo(ax - 195, bay_y - 120)
            arch.quadTo(ax - 195, bay_y - 310, ax, bay_y - 360)
            arch.quadTo(ax + 195, bay_y - 310, ax + 195, bay_y - 120)
            arch.lineTo(ax + 195, bay_y + 380)
            arch.closeSubpath()
            p.setPen(QPen(surf.lighter(135), 7.0))
            if style == "stained_glass":
                sg = QLinearGradient(ax - 160, bay_y - 340, ax + 160, bay_y + 320)
                sg.setColorAt(0.0, QColor(pal[0]))
                sg.setColorAt(0.5, QColor(pal[2]))
                sg.setColorAt(1.0, QColor(pal[4]))
                p.setBrush(sg)
            else:
                p.setBrush(QColor(0, 0, 0, 52))
            p.drawPath(arch)

    # Warm ambient torchlight center glow
    _draw_glow(p, W * 0.5, H * 0.36, 780, spec["accent"], 46)

    shelf_ys = [460, 850, 1240, 1630, 2020, 2410, 2800]
    for sy in shelf_ys:
        x = 62.0
        while x < W - 115:
            c1 = QColor(rng.choice(pal))
            c2 = QColor(rng.choice(pal))
            p.setPen(pen)

            if style == "potions":
                fr = rng.uniform(30, 44)
                cx, cy = x + fr + 8, sy - fr
                if rng.random() < 0.35:
                    _draw_glow(p, cx, cy, fr * 1.9, c1, 88)
                p.setBrush(QColor("#92400E"))
                p.drawRoundedRect(QRectF(cx - 10, cy - fr - 34, 20, 18), 4, 4)
                p.setBrush(QColor(220, 245, 255, 140))
                p.drawRect(QRectF(cx - 11, cy - fr - 20, 22, 26))
                p.setBrush(c1)
                p.drawEllipse(QPointF(cx, cy), fr, fr)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255, 160))
                p.drawEllipse(QPointF(cx - fr * 0.32, cy - fr * 0.30), fr * 0.18, fr * 0.28)
                x += fr * 2 + rng.uniform(14, 24)

            elif style == "clockwork":
                gr = rng.uniform(40, 62)
                cx, cy = x + gr + 6, sy - gr - 6
                p.setBrush(QColor("#D97706") if rng.random() < 0.65 else c1)
                # Cogwheel teeth
                for k in range(8):
                    ang = math.radians(k * 45)
                    p.drawEllipse(QPointF(cx + math.cos(ang) * gr * 0.92, cy + math.sin(ang) * gr * 0.92), 11, 11)
                p.drawEllipse(QPointF(cx, cy), gr * 0.84, gr * 0.84)
                p.setBrush(QColor(spec["bg_bot"]))
                p.drawEllipse(QPointF(cx, cy), gr * 0.34, gr * 0.34)
                x += gr * 2 + rng.uniform(10, 18)

            elif style == "armory":
                sw = rng.uniform(86, 118)
                sh_h = rng.uniform(128, 175)
                cx = x + sw * 0.5
                # Heraldic shield
                shield = QPainterPath()
                shield.moveTo(x + 8, sy - sh_h)
                shield.lineTo(x + sw - 8, sy - sh_h)
                shield.lineTo(x + sw - 8, sy - sh_h * 0.42)
                shield.quadTo(x + sw - 8, sy - 14, cx, sy)
                shield.quadTo(x + 8, sy - 14, x + 8, sy - sh_h * 0.42)
                shield.closeSubpath()
                p.setBrush(c1)
                p.drawPath(shield)
                p.setBrush(c2)
                p.drawRect(QRectF(cx - 10, sy - sh_h + 6, 20, sh_h * 0.72))
                p.drawRect(QRectF(x + 12, sy - sh_h * 0.62, sw - 24, 18))
                x += sw + rng.uniform(12, 22)

            elif style == "crypt_gems":
                gw = rng.uniform(82, 124)
                cx = x + gw * 0.5
                # Glowing crystal cluster (plenty of emerald green decoys!)
                gem_c = _pick_green_decoy(rng, pal) if rng.random() < 0.42 else c1
                for ox, h_g, w_g in ((-24, 115, 22), (0, 165, 28), (24, 125, 22)):
                    p.setBrush(gem_c if ox == 0 else gem_c.lighter(120))
                    p.drawPolygon(QPolygonF([
                        QPointF(cx + ox - w_g, sy),
                        QPointF(cx + ox - w_g * 0.7, sy - h_g * 0.78),
                        QPointF(cx + ox, sy - h_g),
                        QPointF(cx + ox + w_g * 0.7, sy - h_g * 0.78),
                        QPointF(cx + ox + w_g, sy),
                    ]))
                x += gw + rng.uniform(10, 20)

            elif style == "observatory":
                ow = rng.uniform(96, 134)
                cx = x + ow * 0.5
                p.setBrush(QColor("#D97706"))
                p.drawPolygon(QPolygonF([QPointF(cx - 32, sy), QPointF(cx + 32, sy), QPointF(cx + 16, sy - 32), QPointF(cx - 16, sy - 32)]))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor("#FACC15"), 5.0))
                p.drawEllipse(QPointF(cx, sy - 92), 48, 48)
                p.drawEllipse(QPointF(cx, sy - 92), 48, 20)
                p.setPen(pen)
                p.setBrush(c1)
                p.drawEllipse(QPointF(cx, sy - 92), 20, 20)
                x += ow + rng.uniform(12, 22)

            elif style == "scrolls":
                sw = rng.uniform(92, 124)
                for idx in range(3):
                    ry_s = sy - 24 - idx * 28
                    p.setBrush(QColor("#FEF3C7"))
                    p.drawRoundedRect(QRectF(x + idx * 6, ry_s, sw - 18, 24), 10, 10)
                    p.setBrush(c1 if idx % 2 == 0 else _pick_green_decoy(rng, pal))
                    p.drawRect(QRectF(x + sw * 0.44, ry_s, 14, 24))
                x += sw + rng.uniform(10, 18)

            else:  # wizard_books & stained_glass
                if rng.random() < 0.62:
                    bx = x
                    for _ in range(rng.randint(4, 6)):
                        if bx > W - 95:
                            break
                        bw = rng.uniform(24, 36)
                        bh = rng.uniform(135, 218)
                        p.setBrush(QColor(rng.choice(pal)))
                        p.drawRoundedRect(QRectF(bx, sy - bh, bw, bh), 4, 4)
                        p.setPen(QPen(QColor("#FACC15"), 3.0))
                        p.drawLine(QPointF(bx + 4, sy - bh + 24), QPointF(bx + bw - 4, sy - bh + 24))
                        p.drawLine(QPointF(bx + 4, sy - 24), QPointF(bx + bw - 4, sy - 24))
                        p.setPen(pen)
                        bx += bw + 3
                    x = bx + rng.uniform(8, 16)
                else:
                    # Crystal ball or glowing emerald flask
                    cr = rng.uniform(34, 44)
                    cx, cy = x + cr + 8, sy - cr - 22
                    p.setBrush(QColor("#D97706"))
                    p.drawRect(QRectF(cx - 24, sy - 24, 48, 24))
                    p.setBrush(c1)
                    p.drawEllipse(QPointF(cx, cy), cr, cr)
                    x += cr * 2 + rng.uniform(16, 24)

        # Heavy carved stone/mahogany ledge
        p.setPen(pen)
        sg = QLinearGradient(0, sy, 0, sy + 38)
        sg.setColorAt(0.0, surf.lighter(120))
        sg.setColorAt(1.0, surf.darker(145))
        p.setBrush(sg)
        p.drawRect(QRectF(36, sy, W - 72, 36))

    # Tall carved side castle pillars
    p.setPen(pen)
    p.setBrush(surf.darker(125))
    p.drawRect(QRectF(0, 0, 48, H))
    p.drawRect(QRectF(W - 48, 0, 48, H))

    # Floating enchanted candles / torches
    for cy_c in (180, 620, 1400, 2180):
        for cx_c in (240, 810, 1380):
            cx_j = cx_c + rng.uniform(-60, 60)
            _draw_glow(p, cx_j, cy_c - 44, 72, "#FDE047", 125)
            p.setPen(pen)
            p.setBrush(QColor("#FFFBEB"))
            p.drawRoundedRect(QRectF(cx_j - 8, cy_c - 34, 16, 46), 4, 4)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#FB923C"))
            p.drawEllipse(QPointF(cx_j, cy_c - 44), 8, 13)
            p.setBrush(QColor("#FEF08A"))
            p.drawEllipse(QPointF(cx_j, cy_c - 42), 4, 7)


# ------------------------------------------------------------------ 8. city_skyline
def _render_city_skyline(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    dark = _is_dark(spec["bg_top"])
    pen = QPen(QColor("#0F172A"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Moon / Sun + stars or clouds
    cel_x = W * rng.uniform(0.22, 0.78)
    _draw_glow(p, cel_x, 210, 210, "#FEF08A" if dark else "#FFFFFF", 95)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#FEF9C3"))
    p.drawEllipse(QPointF(cel_x, 210), 74, 74)
    if dark:
        for _ in range(55):
            p.setBrush(QColor(255, 255, 255, rng.randint(120, 240)))
            p.drawEllipse(QPointF(rng.uniform(20, W - 20), rng.uniform(20, 560)), 3.2, 3.2)
    else:
        for cx, cy in ((280, 180), (1180, 240), (720, 340)):
            _draw_cloud(p, cx, cy, 240, 80, QColor(255, 255, 255, 185))

    # 4 tiered overlapping rows of multi-story city facades (back-to-front vertical stack!)
    tier_specs = [
        (560, 740, 5),
        (1140, 760, 5),
        (1740, 780, 4),
        (2320, 620, 4),
    ]
    for ti, (top_y, bh_base, n_bld) in enumerate(tier_specs):
        bw = (W - 40) / float(n_bld)
        for bi in range(n_bld):
            bx = 20 + bi * bw + rng.uniform(-12, 12)
            by = top_y + rng.uniform(-75, 55)
            bh = bh_base + 140
            b_col = QColor(rng.choice(pal))
            if dark and style in ("neon_tokyo", "cyber_tower", "art_deco", "rainy_alley"):
                b_col = b_col.darker(220)
            p.setPen(pen)
            p.setBrush(b_col)
            p.drawRect(QRectF(bx, by, bw - 8, bh))

            # Distinct architectural roofline per style
            if style == "canal_europe":
                # Stepped Dutch gable roof
                p.drawPolygon(QPolygonF([QPointF(bx, by), QPointF(bx + (bw - 8) * 0.5, by - 76), QPointF(bx + bw - 8, by)]))
            elif style == "pastel_hill":
                # Terracotta sloped tile roof
                p.setBrush(QColor("#C2410C"))
                p.drawPolygon(QPolygonF([QPointF(bx - 8, by), QPointF(bx + (bw - 8) * 0.5, by - 58), QPointF(bx + bw, by)]))
            elif style == "art_deco":
                # Stepped gold crown spire
                p.setBrush(QColor("#FACC15"))
                p.drawRect(QRectF(bx + bw * 0.22, by - 44, bw * 0.52, 44))
                p.drawPolygon(QPolygonF([QPointF(bx + bw * 0.42, by - 44), QPointF(bx + bw * 0.48, by - 115), QPointF(bx + bw * 0.54, by - 44)]))
            elif style in ("brownstone", "rooftop_garden"):
                # Wooden rooftop water tower OR lush rooftop plants!
                if rng.random() < 0.45:
                    p.setBrush(QColor("#78350F"))
                    p.drawRect(QRectF(bx + bw * 0.30, by - 68, 56, 46))
                    p.drawPolygon(QPolygonF([QPointF(bx + bw * 0.28, by - 68), QPointF(bx + bw * 0.30 + 28, by - 96), QPointF(bx + bw * 0.30 + 62, by - 68)]))
                else:
                    for gx in (0.25, 0.50, 0.75):
                        p.setBrush(_pick_green_decoy(rng, pal))
                        p.drawEllipse(QPointF(bx + bw * gx, by - 22), 28, 24)

            # Glowing apartment windows + potted balcony boxes!
            cols_w = 3
            rows_w = 4
            pad_x = (bw - 24) / float(cols_w)
            for wr in range(rows_w):
                wy = by + 32 + wr * 116
                if wy > H - 140:
                    break
                for wc in range(cols_w):
                    wx = bx + 14 + wc * pad_x
                    lit = rng.random() < (0.76 if dark else 0.55)
                    w_col = QColor("#FEF08A") if lit else QColor("#334155")
                    if lit and style in ("neon_tokyo", "cyber_tower") and rng.random() < 0.35:
                        w_col = QColor(rng.choice(pal))
                    p.setPen(pen)
                    p.setBrush(w_col)
                    p.drawRoundedRect(QRectF(wx, wy, pad_x - 16, 68), 6, 6)
                    # Potted green window flowerbox / awning!
                    if rng.random() < 0.36:
                        p.setBrush(_pick_green_decoy(rng, pal))
                        p.drawEllipse(QPointF(wx + (pad_x - 16) * 0.5, wy + 68), (pad_x - 16) * 0.46, 12)
                        p.setBrush(QColor("#9A3412"))
                        p.drawRect(QRectF(wx - 2, wy + 66, pad_x - 12, 14))

            # Hanging vertical neon signs on neon_tokyo / cyber_tower / rainy_alley
            if style in ("neon_tokyo", "cyber_tower", "rainy_alley") and rng.random() < 0.65:
                nc = QColor(rng.choice(pal))
                sx_n = bx + bw - 34
                sy_n = by + rng.uniform(60, 220)
                p.setPen(QPen(nc, 4.5))
                p.setBrush(QColor("#0B0D1F"))
                p.drawRoundedRect(QRectF(sx_n, sy_n, 42, 145), 8, 8)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(nc)
                for dy_b in range(18, 128, 28):
                    p.drawRect(QRectF(sx_n + 10, sy_n + dy_b, 22, 14))

            # Wrought-iron fire escape zigzag on brownstones
            if style == "brownstone" and bi % 2 == 0:
                p.setPen(QPen(QColor("#111827"), 4.0))
                for fy in range(int(by + 115), int(by + 420), 116):
                    p.drawLine(QPointF(bx + 18, fy), QPointF(bx + bw - 26, fy))
                    p.drawLine(QPointF(bx + 26, fy), QPointF(bx + bw - 34, fy + 116))

    # Ground street awning row / canal water reflection / colorful umbrellas
    if style == "canal_europe":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(spec["surface"]))
        p.drawRect(QRectF(0, H - 240, W, 240))
        p.setPen(QPen(QColor(255, 255, 255, 145), 4.5))
        for ry in range(H - 210, H - 20, 44):
            for rx in range(40, W, 220):
                p.drawLine(rx, ry, rx + 110, ry)
    elif style == "rainy_alley":
        for ux in range(90, W - 70, 165):
            p.setPen(pen)
            p.setBrush(QColor(rng.choice(pal)))
            p.drawChord(QRectF(ux - 64, H - 210, 128, 108), 0, 180 * 16)
    else:
        for ax in range(30, W - 180, 320):
            _draw_striped_awning(p, ax, H - 190, 290, 62, QColor(rng.choice(pal)), QColor("#FFFBEB"), pen, stripes=6)


# ------------------------------------------------------------------ 9. festival_crowd
def _render_festival_crowd(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    dark = _is_dark(spec["bg_top"])
    pen = QPen(QColor("#181224"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Iconic festival focal centerpiece in upper half!
    if style == "carnival":
        # Giant glowing Ferris Wheel
        fx, fy, fr = W * 0.5, 640.0, 420.0
        _draw_glow(p, fx, fy, 460, spec["accent"], 60)
        p.setPen(QPen(QColor("#FEF08A"), 9.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(fx, fy), fr, fr)
        p.drawEllipse(QPointF(fx, fy), fr * 0.72, fr * 0.72)
        for k in range(12):
            ang = math.radians(k * 30)
            gx, gy = fx + math.cos(ang) * fr, fy + math.sin(ang) * fr
            p.setPen(QPen(QColor("#E2E8F0"), 4.0))
            p.drawLine(QPointF(fx, fy), QPointF(gx, gy))
            p.setPen(pen)
            p.setBrush(QColor(pal[k % len(pal)]))
            p.drawRoundedRect(QRectF(gx - 28, gy - 16, 56, 44), 12, 12)
    elif style == "fireworks":
        # Bursting radiant fireworks across night sky
        for fwx, fwy, fwr, fc in ((340, 340, 210, pal[0]), (1160, 290, 240, pal[1]), (760, 560, 220, pal[2]), (320, 820, 175, pal[3])):
            _draw_glow(p, fwx, fwy, fwr * 1.1, fc, 85)
            p.setPen(QPen(QColor(fc), 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for k in range(16):
                ang = math.radians(k * 22.5)
                p.drawLine(QPointF(fwx + math.cos(ang) * 26, fwy + math.sin(ang) * 26),
                           QPointF(fwx + math.cos(ang) * fwr, fwy + math.sin(ang) * fwr))
    elif style == "music_stage":
        # Sweeping concert spotlight beams + stage arch
        for bx, col_i in ((160, 0), (540, 1), (1080, 2), (1460, 3)):
            bc = QColor(pal[col_i % len(pal)])
            bc.setAlpha(72)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bc)
            p.drawPolygon(QPolygonF([QPointF(bx, 0), QPointF(bx + 60, 0), QPointF(W * 0.5 + (bx - 810) * 0.4, 1180), QPointF(W * 0.5 + (bx - 810) * 0.4 - 160, 1180)]))
    elif style == "circus":
        # Big-top radiating circus canopy stripes from top center
        p.setPen(pen)
        for k in range(12):
            p.setBrush(QColor(pal[k % 2]) if k % 2 == 0 else QColor("#FFFBEB"))
            p.drawPolygon(QPolygonF([QPointF(W * 0.5, -40), QPointF(k * 160 - 160, 920), QPointF((k + 1) * 160 - 160, 920)]))

    # Floating hot air balloons / sky lanterns / balloon clusters in upper & mid sky
    if style == "balloons":
        for _ in range(34):
            bx, by = rng.uniform(70, W - 70), rng.uniform(140, 1850)
            br = rng.uniform(44, 96)
            c1, c2 = QColor(rng.choice(pal)), QColor(rng.choice(pal))
            p.setPen(pen)
            p.setBrush(QColor("#78350F"))
            p.drawRect(QRectF(bx - br * 0.20, by + br * 1.15, br * 0.40, br * 0.30))
            p.drawLine(QPointF(bx - br * 0.16, by + br * 0.85), QPointF(bx - br * 0.16, by + br * 1.15))
            p.drawLine(QPointF(bx + br * 0.16, by + br * 0.85), QPointF(bx + br * 0.16, by + br * 1.15))
            p.setBrush(c1)
            p.drawEllipse(QPointF(bx, by), br, br * 1.05)
            p.setBrush(c2)
            p.drawEllipse(QPointF(bx, by), br * 0.52, br * 1.04)
            p.setBrush(QColor("#FFFBEB"))
            p.drawRect(QRectF(bx - br * 0.92, by - 10, br * 1.84, 20))
    elif style == "lantern_fest":
        for _ in range(62):
            lx, ly = rng.uniform(50, W - 50), rng.uniform(100, 1980)
            lr = rng.uniform(22, 48)
            lc = QColor(rng.choice(pal))
            if dark and rng.random() < 0.35:
                _draw_glow(p, lx, ly, lr * 1.8, lc, 75)
            p.setPen(pen)
            p.setBrush(lc)
            p.drawRoundedRect(QRectF(lx - lr * 0.72, ly - lr, lr * 1.44, lr * 1.9), lr * 0.48, lr * 0.48)
            p.setBrush(QColor("#FEF08A"))
            p.drawEllipse(QPointF(lx, ly + lr * 0.6), lr * 0.34, lr * 0.22)
    else:
        # Floating festive balloon clusters
        for _ in range(44):
            bx, by = rng.uniform(60, W - 60), rng.uniform(180, 1850)
            br = rng.uniform(26, 48)
            p.setPen(QPen(QColor("#CBD5E1"), 2.5))
            p.drawLine(QPointF(bx, by + br), QPointF(bx + rng.uniform(-12, 12), by + br + 78))
            p.setPen(pen)
            p.setBrush(QColor(rng.choice(pal)))
            p.drawEllipse(QPointF(bx, by), br * 0.86, br)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 130))
            p.drawEllipse(QPointF(bx - br * 0.28, by - br * 0.32), br * 0.20, br * 0.28)

    # Criss-crossing pennant bunting strings
    for by in (220, 740, 1340, 1940):
        _draw_bunting(p, W, by, 54, pal, pen, n_flags=16, flag_h=52)

    # Tiered rows of striped festival booths, tents, holiday wreaths & lively crowd!
    for row_y in (1180, 1740, 2320):
        for tx in (44, 434, 824, 1214):
            tw, th = 356.0, 380.0
            c1 = QColor(rng.choice(pal))
            c2 = QColor("#FFFBEB")
            # Booth frame & shadowed open stall window + warm striped counter
            p.setPen(pen)
            p.setBrush(QColor("#1E1B2E") if dark else QColor("#2E2333"))
            p.drawRect(QRectF(tx + 12, row_y + 112, tw - 24, th - 112))
            p.setBrush(c1.darker(115))
            p.drawRect(QRectF(tx + 12, row_y + 258, tw - 24, th - 258))
            p.setBrush(QColor("#D6A77A"))
            p.drawRect(QRectF(tx + 6, row_y + 244, tw - 12, 22))
            # Pointed striped carnival tent roof
            for s in range(6):
                x0 = tx + s * (tw / 6.0)
                x1 = tx + (s + 1) * (tw / 6.0)
                p.setBrush(c1 if s % 2 == 0 else c2)
                p.drawPolygon(QPolygonF([QPointF(tx + tw * 0.5, row_y - 26), QPointF(x0, row_y + 114), QPointF(x1, row_y + 114)]))
            # Little flag on tent peak
            p.setBrush(QColor(rng.choice(pal)))
            p.drawPolygon(QPolygonF([QPointF(tx + tw * 0.5, row_y - 68), QPointF(tx + tw * 0.5 + 38, row_y - 52), QPointF(tx + tw * 0.5, row_y - 36)]))
            # Evergreen wreath decoy for holiday_fair or festive booth prizes sitting on counter & hanging above!
            if style == "holiday_fair":
                p.setBrush(_pick_green_decoy(rng, pal))
                p.drawEllipse(QPointF(tx + tw * 0.5, row_y + 182), 46, 46)
                p.setBrush(QColor("#1E1B2E"))
                p.drawEllipse(QPointF(tx + tw * 0.5, row_y + 182), 20, 20)
                p.setBrush(QColor("#EF4444"))
                p.drawEllipse(QPointF(tx + tw * 0.5, row_y + 220), 12, 12)
            else:
                for pi in range(5):
                    px_p = tx + 48 + pi * 64
                    pc = QColor(rng.choice(pal))
                    p.setBrush(pc)
                    p.drawEllipse(QPointF(px_p, row_y + 222), 20, 22)
                    p.drawEllipse(QPointF(px_p, row_y + 194), 13, 13)
                    # Hanging prize star above counter
                    if pi % 2 == 1:
                        _draw_star(p, px_p, row_y + 148, 18, 8, QColor("#FEF08A"), pen)

    # Dense cheerful festival crowd hats/heads along lower foreground!
    for cy in (2520, 2650, 2780):
        for cx in range(42, W - 20, 74):
            cx_j = cx + rng.uniform(-14, 14)
            p.setPen(pen)
            p.setBrush(QColor(rng.choice(pal)))
            p.drawEllipse(QPointF(cx_j, cy + 40), 34, 38)
            p.setBrush(QColor(rng.choice(["#FDE68A", "#FDBA74", "#D97706", "#92400E"])))
            p.drawEllipse(QPointF(cx_j, cy), 22, 22)
            if rng.random() < 0.65:
                p.setBrush(QColor(rng.choice(pal)))
                p.drawChord(QRectF(cx_j - 24, cy - 26, 48, 30), 0, 180 * 16)


# ------------------------------------------------------------------ 10. cosmic_galaxy
def _render_cosmic_galaxy(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    pen = QPen(QColor("#090616"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Sweeping diagonal luminous nebula washes
    for nx, ny, nr, ci in (
        (260, 420, 460, 0),
        (1240, 820, 500, 1),
        (460, 1540, 520, 2),
        (1180, 2260, 480, 3),
        (640, 2680, 420, 4),
    ):
        _draw_glow(p, nx, ny, nr, pal[ci % len(pal)], 54)

    # Dense starfield (dots + 4-point cross sparkles)
    p.setPen(Qt.PenStyle.NoPen)
    for _ in range(180):
        sx, sy = rng.uniform(15, W - 15), rng.uniform(15, H - 15)
        r = rng.uniform(2.0, 5.5)
        p.setBrush(QColor(rng.choice(["#FFFFFF", "#FEF08A", "#BAE6FD", "#FBCFE8", "#86EFAC"])))
        p.drawEllipse(QPointF(sx, sy), r, r)
    for _ in range(36):
        sx, sy = rng.uniform(30, W - 30), rng.uniform(30, H - 30)
        sz = rng.uniform(8, 16)
        p.setBrush(QColor("#FFFFFF"))
        p.drawRect(QRectF(sx - sz, sy - 2, sz * 2, 4))
        p.drawRect(QRectF(sx - 2, sy - sz, 4, sz * 2))

    # Dramatic centerpiece for black_hole
    if style == "black_hole":
        bx, by = W * 0.5, 920.0
        _draw_glow(p, bx, by, 520, spec["accent"], 115)
        for rr, col_i in ((390, 0), (310, 1), (240, 2)):
            p.setPen(QPen(QColor(pal[col_i % len(pal)]), 14.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.save()
            p.translate(bx, by)
            p.rotate(-18)
            p.drawEllipse(QPointF(0, 0), rr, rr * 0.34)
            p.restore()
        p.setPen(QPen(QColor("#FEF08A"), 8.0))
        p.setBrush(QColor("#020208"))
        p.drawEllipse(QPointF(bx, by), 155, 155)

    # Ringed planets & patterned exoplanets
    n_planets = 16 if style in ("ringed_planets", "alien_moons") else 10
    for _ in range(n_planets):
        px, py = rng.uniform(110, W - 110), rng.uniform(220, H - 180)
        pr = rng.uniform(54, 138)
        c1, c2 = QColor(rng.choice(pal)), QColor(rng.choice(pal))
        ang = rng.uniform(-28, 28)
        has_ring = rng.random() < (0.72 if style == "ringed_planets" else 0.45)
        # Back ring arc
        if has_ring:
            p.save()
            p.translate(px, py)
            p.rotate(ang)
            p.setPen(QPen(c2, 14.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawArc(QRectF(-pr * 1.72, -pr * 0.42, pr * 3.44, pr * 0.84), 0, 180 * 16)
            p.restore()
        # Planet sphere with bands/craters
        p.setPen(pen)
        pg = QRadialGradient(QPointF(px - pr * 0.3, py - pr * 0.3), pr * 1.35)
        pg.setColorAt(0.0, c1.lighter(135))
        pg.setColorAt(0.65, c1)
        pg.setColorAt(1.0, c1.darker(180))
        p.setBrush(pg)
        p.drawEllipse(QPointF(px, py), pr, pr)
        # Surface craters
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 48))
        for _ in range(3):
            p.drawEllipse(QPointF(px + rng.uniform(-pr * 0.45, pr * 0.45), py + rng.uniform(-pr * 0.45, pr * 0.45)),
                          pr * rng.uniform(0.10, 0.22), pr * rng.uniform(0.08, 0.18))
        # Front ring arc
        if has_ring:
            p.save()
            p.translate(px, py)
            p.rotate(ang)
            p.setPen(QPen(c2, 14.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawArc(QRectF(-pr * 1.72, -pr * 0.42, pr * 3.44, pr * 0.84), 180 * 16, 180 * 16)
            p.restore()

    # Style-specific rich cosmic foreground clutter
    if style == "ufo_fleet":
        for _ in range(28):
            ux, uy = rng.uniform(90, W - 90), rng.uniform(220, H - 160)
            ur = rng.uniform(42, 74)
            # Glowing green tractor beam!
            beam_c = _pick_green_decoy(rng, pal)
            beam_c.setAlpha(68)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(beam_c)
            p.drawPolygon(QPolygonF([QPointF(ux - ur * 0.35, uy + 10), QPointF(ux + ur * 0.35, uy + 10),
                                     QPointF(ux + ur * 0.72, uy + 115), QPointF(ux - ur * 0.72, uy + 115)]))
            # Glass dome + saucer hull
            p.setPen(pen)
            p.setBrush(_pick_green_decoy(rng, pal))
            p.drawChord(QRectF(ux - ur * 0.46, uy - ur * 0.56, ur * 0.92, ur * 0.84), 0, 180 * 16)
            p.setBrush(QColor(rng.choice(pal)))
            p.drawEllipse(QPointF(ux, uy), ur, ur * 0.32)
            for lx in (-0.55, 0.0, 0.55):
                p.setBrush(QColor("#FEF08A"))
                p.drawEllipse(QPointF(ux + ur * lx, uy), 6.5, 6.5)

    elif style == "space_station":
        for _ in range(22):
            sx, sy = rng.uniform(110, W - 110), rng.uniform(240, H - 180)
            p.save()
            p.translate(sx, sy)
            p.rotate(rng.uniform(-25, 25))
            p.setPen(pen)
            # Solar panel wings
            p.setBrush(QColor("#1D4ED8"))
            p.drawRect(QRectF(-115, -24, 72, 48))
            p.drawRect(QRectF(43, -24, 72, 48))
            # Core station cylinder & green/cyan observation dome
            p.setBrush(QColor("#E2E8F0"))
            p.drawRoundedRect(QRectF(-44, -34, 88, 68), 16, 16)
            p.setBrush(QColor(rng.choice(pal)))
            p.drawEllipse(QPointF(0, 0), 22, 22)
            p.restore()

    elif style == "nebula_crystals":
        for _ in range(42):
            cx, cy = rng.uniform(70, W - 70), rng.uniform(200, H - 140)
            cr = rng.uniform(26, 62)
            p.save()
            p.translate(cx, cy)
            p.rotate(rng.uniform(0, 360))
            p.setPen(pen)
            p.setBrush(QColor(rng.choice(pal)))
            p.drawPolygon(QPolygonF([QPointF(0, -cr), QPointF(cr * 0.55, 0), QPointF(0, cr), QPointF(-cr * 0.55, 0)]))
            p.restore()

    elif style == "comet_shower":
        for _ in range(28):
            cx, cy = rng.uniform(100, W - 100), rng.uniform(180, H - 160)
            cr = rng.uniform(18, 36)
            cc = QColor(rng.choice(pal))
            tc = QColor(cc)
            tc.setAlpha(135)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(tc)
            p.drawPolygon(QPolygonF([QPointF(cx, cy - cr * 0.7), QPointF(cx, cy + cr * 0.7), QPointF(cx - cr * 5.2, cy - cr * 3.0)]))
            p.setPen(pen)
            p.setBrush(cc)
            p.drawEllipse(QPointF(cx, cy), cr, cr)

    # Dense tumbling asteroid belt & tiny rockets across all cosmic styles
    n_ast = 55 if style == "asteroid_belt" else 32
    for _ in range(n_ast):
        ax, ay = rng.uniform(40, W - 40), rng.uniform(160, H - 100)
        ar = rng.uniform(18, 52)
        p.setPen(pen)
        p.setBrush(QColor(rng.choice(["#64748B", "#475569", "#78716C", rng.choice(pal)])))
        pts = [QPointF(ax + math.cos(math.radians(a)) * ar * rng.uniform(0.75, 1.15),
                       ay + math.sin(math.radians(a)) * ar * rng.uniform(0.75, 1.15)) for a in range(0, 360, 51)]
        p.drawPolygon(QPolygonF(pts))

    # Cute miniature space rockets & satellites
    for _ in range(14):
        rx, ry = rng.uniform(100, W - 100), rng.uniform(220, H - 180)
        p.save()
        p.translate(rx, ry)
        p.rotate(rng.uniform(-45, 45))
        p.setPen(pen)
        p.setBrush(QColor("#F8FAFC"))
        p.drawEllipse(QPointF(0, 0), 22, 52)
        p.setBrush(QColor(rng.choice(pal)))
        p.drawPolygon(QPolygonF([QPointF(-20, 22), QPointF(-38, 52), QPointF(-10, 42)]))
        p.drawPolygon(QPolygonF([QPointF(20, 22), QPointF(38, 52), QPointF(10, 42)]))
        p.setBrush(_pick_green_decoy(rng, pal))
        p.drawEllipse(QPointF(0, -10), 12, 12)
        p.restore()


# ------------------------------------------------------------------ 11. cozy_room
def _render_cozy_room(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    dark = _is_dark(spec["bg_top"])
    surf = QColor(spec["surface"])
    pen = QPen(QColor("#1A1318" if dark else "#3B2820"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Subtle cozy wallpaper stripe or greenhouse glass mullions
    if style == "greenhouse_loft":
        p.setPen(QPen(QColor("#FFFFFF"), 10.0))
        for gx in range(0, W + 1, 270):
            p.drawLine(gx, 0, gx, 1100)
        for gy in range(0, 1101, 220):
            p.drawLine(0, gy, W, gy)
    else:
        p.setPen(Qt.PenStyle.NoPen)
        st_c = QColor(255, 255, 255, 18 if dark else 46)
        for sx in range(0, W, 110):
            p.setBrush(st_c)
            p.drawRect(QRectF(sx, 0, 55, H))

    # Cozy Window in upper-left/center showing night stars or sunny sky + curtains!
    win_x, win_y, win_w, win_h = 110.0, 180.0, 560.0, 620.0
    p.setPen(pen)
    wg = QLinearGradient(win_x, win_y, win_x, win_y + win_h)
    wg.setColorAt(0.0, QColor("#0F172A" if dark else "#38BDF8"))
    wg.setColorAt(1.0, QColor("#312E81" if dark else "#BAE6FD"))
    p.setBrush(wg)
    p.drawRoundedRect(QRectF(win_x, win_y, win_w, win_h), 12, 12)
    if dark:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FEF08A"))
        p.drawEllipse(QPointF(win_x + 420, win_y + 120), 42, 42)
        for _ in range(18):
            p.drawEllipse(QPointF(rng.uniform(win_x + 30, win_x + win_w - 30), rng.uniform(win_y + 30, win_y + 360)), 3.5, 3.5)
    else:
        _draw_cloud(p, win_x + 220, win_y + 160, 190, 70, QColor("#FFFFFF"))
        _draw_cloud(p, win_x + 410, win_y + 280, 160, 60, QColor("#FFFFFF"))
    # Window panes & wooden frame
    p.setPen(QPen(surf.lighter(115), 14.0))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(win_x, win_y, win_w, win_h))
    p.drawLine(QPointF(win_x + win_w * 0.5, win_y), QPointF(win_x + win_w * 0.5, win_y + win_h))
    p.drawLine(QPointF(win_x, win_y + win_h * 0.5), QPointF(win_x + win_w, win_y + win_h * 0.5))

    # Gallery Wall of Framed Art Posters / Polaroids / Guitars / Pegboards on upper-right!
    poster_rects = [
        (740, 180, 230, 280), (1010, 170, 250, 200), (1300, 190, 230, 270),
        (750, 500, 220, 260), (1010, 410, 260, 350), (1310, 500, 220, 260),
    ]
    for px, py, pw, ph in poster_rects:
        c1, c2 = QColor(rng.choice(pal)), QColor(rng.choice(pal))
        p.setPen(pen)
        p.setBrush(QColor("#FFFBEB"))
        p.drawRoundedRect(QRectF(px, py, pw, ph), 8, 8)
        p.setBrush(c1)
        p.drawRect(QRectF(px + 16, py + 16, pw - 32, ph - 32))
        p.setBrush(c2)
        p.drawEllipse(QPointF(px + pw * 0.5, py + ph * 0.48), min(pw, ph) * 0.26, min(pw, ph) * 0.26)

    # Draped Warm Glowing Fairy Lights across the room!
    for fy, sag in ((140, 58), (850, 46), (1440, 42)):
        rope = QPainterPath()
        rope.moveTo(0, fy)
        rope.quadTo(W * 0.5, fy + sag * 2.0, W, fy)
        p.setPen(QPen(QColor("#475569"), 3.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(rope)
        for bi in range(13):
            pt = rope.pointAtPercent((bi + 0.5) / 13.0)
            bc = QColor("#FEF08A") if style != "gaming_den" else QColor(pal[bi % len(pal)])
            if dark:
                _draw_glow(p, pt.x(), pt.y() + 10, 46, bc, 95)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bc)
            p.drawEllipse(QPointF(pt.x(), pt.y() + 10), 10, 12)

    # 4 Ultra-packed Cozy Wall Shelves + Lower Desk/Bookshelf Tiers overflowing with plants, mugs, plushies, books, gadgets!
    tier_ys = [1220, 1660, 2120, 2620]
    for ti, sy in enumerate(tier_ys):
        x = 68.0
        while x < W - 130:
            c1 = QColor(rng.choice(pal))
            c2 = QColor(rng.choice(pal))
            p.setPen(pen)
            # Frequent lush potted plants (natural green camouflage!)
            plant_prob = 0.52 if style in ("plant_studio", "greenhouse_loft") else 0.24
            if rng.random() < plant_prob:
                pw = rng.uniform(86, 134)
                _draw_potted_plant(p, x + pw * 0.5, sy, pw, rng.uniform(145, 225),
                                   QColor(rng.choice(["#C2410C", "#F59E0B", "#E2E8F0", "#F472B6"])),
                                   _pick_green_decoy(rng, pal), pen, cactus=(rng.random() < 0.35))
                x += pw + rng.uniform(10, 20)
                continue

            roll = rng.random()
            if style in ("lofi_desk", "gaming_den") and ti >= 2 and roll < 0.36:
                # Glowing desktop monitor + keyboard
                mw, mh = rng.uniform(220, 280), rng.uniform(155, 195)
                p.setBrush(QColor("#18181B"))
                p.drawRect(QRectF(x + mw * 0.42, sy - 38, mw * 0.16, 38))
                p.drawRoundedRect(QRectF(x + mw * 0.25, sy - 14, mw * 0.50, 14), 5, 5)
                p.drawRoundedRect(QRectF(x, sy - mh - 30, mw, mh), 12, 12)
                p.setBrush(c1)
                p.drawRect(QRectF(x + 12, sy - mh - 18, mw - 24, mh - 24))
                p.setBrush(c2)
                p.drawRect(QRectF(x + 28, sy - mh + 10, mw * 0.45, 24))
                p.drawRect(QRectF(x + 28, sy - mh + 46, mw * 0.65, 16))
                x += mw + rng.uniform(16, 26)
            elif style == "cat_cafe" and roll < 0.38:
                # Sleeping curled cozy cat on cushion!
                cw = rng.uniform(118, 150)
                cx = x + cw * 0.5
                p.setBrush(c2)
                p.drawRoundedRect(QRectF(x, sy - 34, cw, 34), 16, 16)
                cat_c = QColor(rng.choice(["#FB923C", "#F8FAFC", "#475569", "#FDE68A", "#92400E"]))
                p.setBrush(cat_c)
                p.drawEllipse(QPointF(cx, sy - 58), cw * 0.38, 34)
                p.drawEllipse(QPointF(cx - 24, sy - 86), 24, 22)
                p.drawPolygon(QPolygonF([QPointF(cx - 42, sy - 98), QPointF(cx - 38, sy - 122), QPointF(cx - 22, sy - 104)]))
                p.drawPolygon(QPolygonF([QPointF(cx - 22, sy - 104), QPointF(cx - 6, sy - 122), QPointF(cx - 4, sy - 98)]))
                x += cw + rng.uniform(12, 22)
            elif style == "craft_nook" and roll < 0.42:
                # Colorful yarn ball stack + knitting needles
                yr = rng.uniform(36, 48)
                cx = x + yr + 8
                p.setBrush(c1)
                p.drawEllipse(QPointF(cx, sy - yr), yr, yr)
                p.setBrush(c2)
                p.drawEllipse(QPointF(cx + 22, sy - yr * 1.9), yr * 0.78, yr * 0.78)
                p.setPen(QPen(QColor("#78350F"), 5.0))
                p.drawLine(QPointF(cx - 46, sy - yr * 2.4), QPointF(cx + 46, sy - 12))
                x += yr * 2 + 24
            elif roll < 0.35:
                # Cozy stacked books
                bx = x
                for _ in range(rng.randint(4, 6)):
                    bw, bh = rng.uniform(22, 34), rng.uniform(125, 195)
                    p.setBrush(QColor(rng.choice(pal)))
                    p.drawRoundedRect(QRectF(bx, sy - bh, bw, bh), 4, 4)
                    bx += bw + 3
                x = bx + rng.uniform(10, 18)
            elif roll < 0.62:
                # Plushie or desk lamp
                pw = rng.uniform(92, 126)
                cx = x + pw * 0.5
                p.setBrush(c1)
                p.drawEllipse(QPointF(cx, sy - 44), pw * 0.40, 44)
                p.drawEllipse(QPointF(cx, sy - 98), pw * 0.30, 32)
                p.drawEllipse(QPointF(cx - 24, sy - 126), 13, 13)
                p.drawEllipse(QPointF(cx + 24, sy - 126), 13, 13)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#111827"))
                p.drawEllipse(QPointF(cx - 10, sy - 100), 4.5, 4.5)
                p.drawEllipse(QPointF(cx + 10, sy - 100), 4.5, 4.5)
                x += pw + rng.uniform(10, 20)
            else:
                # Cozy ceramic mug / jar / sketchbook
                mw = rng.uniform(76, 104)
                p.setBrush(c1)
                p.drawRoundedRect(QRectF(x + 8, sy - 86, mw - 24, 86), 12, 12)
                p.setBrush(c2)
                p.drawEllipse(QPointF(x + 8 + (mw - 24) * 0.5, sy - 44), 16, 16)
                x += mw + rng.uniform(10, 18)

        # Warm wooden shelf / desk slab
        p.setPen(pen)
        sg = QLinearGradient(0, sy, 0, sy + 42)
        sg.setColorAt(0.0, surf.lighter(120))
        sg.setColorAt(1.0, surf.darker(135))
        p.setBrush(sg)
        p.drawRoundedRect(QRectF(28, sy, W - 56, 38 if ti < 3 else 52), 8, 8)


# ------------------------------------------------------------------ 12. aquarium_zoo
def _render_aquarium_zoo(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    dark = _is_dark(spec["bg_top"])
    pen = QPen(QColor("#0B1926"), 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Luminous caustic sunlight shafts angling down from top water/glass canopy!
    p.setPen(Qt.PenStyle.NoPen)
    for rx in (180, 520, 920, 1280):
        ray_c = QColor("#E0F2FE" if not dark else "#38BDF8")
        ray_c.setAlpha(44 if not dark else 28)
        p.setBrush(ray_c)
        p.drawPolygon(QPolygonF([QPointF(rx, 0), QPointF(rx + 120, 0), QPointF(rx - 140, H * 0.72), QPointF(rx - 320, H * 0.72)]))

    # Layered background reef / kelp / botanical branches / ice shelves
    if style in ("kelp_forest", "coral_reef", "jellyfish"):
        # Tall undulating kelp ribbons (lush green decoys!)
        n_kelp = 28 if style == "kelp_forest" else 12
        for _ in range(n_kelp):
            kx = rng.uniform(40, W - 40)
            kh = rng.uniform(900, 2350)
            kp = QPainterPath()
            kp.moveTo(kx, H)
            y_cur = H
            step = 180
            flip = 1
            while y_cur > H - kh:
                kp.quadTo(kx + 48 * flip, y_cur - step * 0.5, kx, y_cur - step)
                y_cur -= step
                flip *= -1
            p.setPen(QPen(_pick_green_decoy(rng, pal), rng.uniform(16, 30), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(kp)

    # Habitat floor / coral reef / moss mounds / ice ledges
    for fi, fy in enumerate((1180, 1980, 2620)):
        fp = QPainterPath()
        fp.moveTo(0, H)
        fp.lineTo(0, fy)
        fp.cubicTo(W * 0.32, fy - 110, W * 0.68, fy + 90, W, fy - 60)
        fp.lineTo(W, H)
        fp.closeSubpath()
        fc = QColor(spec["surface"]).lighter(120 - fi * 14)
        if style == "jellyfish":
            fc.setAlpha(85)
        p.setPen(pen)
        p.setBrush(fc)
        p.drawPath(fp)

    # Style-specific abundant habitat creatures & flora!
    if style == "jellyfish":
        for _ in range(44):
            jx, jy = rng.uniform(90, W - 90), rng.uniform(180, H - 220)
            jr = rng.uniform(34, 86)
            jc = QColor(rng.choice(pal))
            if rng.random() < 0.32:
                _draw_glow(p, jx, jy, jr * 1.7, jc, 82)
            # Trailing tentacles
            p.setPen(QPen(jc.lighter(135), 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for ti in range(-2, 3):
                tx = jx + ti * jr * 0.28
                tp = QPainterPath()
                tp.moveTo(tx, jy)
                tp.cubicTo(tx - 18, jy + jr * 0.9, tx + 18, jy + jr * 1.6, tx - 8, jy + jr * 2.2)
                p.drawPath(tp)
            # Translucent glowing bell
            bell_c = QColor(jc)
            bell_c.setAlpha(200)
            p.setPen(pen)
            p.setBrush(bell_c)
            p.drawChord(QRectF(jx - jr, jy - jr * 0.9, jr * 2, jr * 1.8), 0, 180 * 16)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 130))
            p.drawEllipse(QPointF(jx - jr * 0.3, jy - jr * 0.45), jr * 0.25, jr * 0.14)

    elif style in ("coral_reef", "kelp_forest", "penguin_ice"):
        # Vibrant corals or icebergs
        for _ in range(36):
            cx, cy = rng.uniform(60, W - 60), rng.uniform(980, H - 60)
            cr = rng.uniform(36, 86)
            p.setPen(pen)
            p.setBrush(QColor(rng.choice(pal)))
            for ang in (-38, 0, 38):
                p.save()
                p.translate(cx, cy)
                p.rotate(ang)
                p.drawRoundedRect(QRectF(-cr * 0.22, -cr * 1.2, cr * 0.44, cr * 1.2), 14, 14)
                p.restore()
        # Teeming schools of striped tropical fish (or penguins!)
        for _ in range(52):
            fx, fy = rng.uniform(70, W - 70), rng.uniform(180, H - 140)
            fr = rng.uniform(24, 52)
            p.setPen(pen)
            if style == "penguin_ice" and rng.random() < 0.48:
                p.setBrush(QColor("#1E293B"))
                p.drawEllipse(QPointF(fx, fy), fr * 0.72, fr * 1.05)
                p.setBrush(QColor("#FFFFFF"))
                p.drawEllipse(QPointF(fx, fy + fr * 0.12), fr * 0.46, fr * 0.72)
                p.setBrush(QColor("#F97316"))
                p.drawPolygon(QPolygonF([QPointF(fx - 8, fy - fr * 0.35), QPointF(fx + 8, fy - fr * 0.35), QPointF(fx, fy - fr * 0.12)]))
            else:
                dir_f = 1 if rng.random() < 0.5 else -1
                fc = QColor(rng.choice(pal))
                p.setBrush(fc)
                p.drawPolygon(QPolygonF([QPointF(fx - dir_f * fr * 0.8, fy), QPointF(fx - dir_f * fr * 1.45, fy - fr * 0.48),
                                         QPointF(fx - dir_f * fr * 1.45, fy + fr * 0.48)]))
                p.drawEllipse(QPointF(fx, fy), fr, fr * 0.62)
                p.setBrush(QColor("#FFFFFF"))
                p.drawRect(QRectF(fx - fr * 0.15, fy - fr * 0.56, fr * 0.24, fr * 1.12))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#0F172A"))
                p.drawEllipse(QPointF(fx + dir_f * fr * 0.50, fy - fr * 0.12), 5.5, 5.5)

    elif style == "koi_pond":
        # Floating green lily pads + gracefully curved colorful koi fish!
        for _ in range(38):
            lx, ly = rng.uniform(60, W - 60), rng.uniform(180, H - 120)
            lr = rng.uniform(44, 96)
            p.setPen(pen)
            p.setBrush(_pick_green_decoy(rng, pal))
            p.drawPie(QRectF(lx - lr, ly - lr, lr * 2, lr * 2), rng.randint(0, 360) * 16, 315 * 16)
            if rng.random() < 0.38:
                p.setBrush(QColor(rng.choice(["#F472B6", "#FFFFFF", "#FDE047"])))
                p.drawEllipse(QPointF(lx, ly), 22, 18)
        for _ in range(34):
            kx, ky = rng.uniform(90, W - 90), rng.uniform(200, H - 160)
            p.save()
            p.translate(kx, ky)
            p.rotate(rng.uniform(0, 360))
            p.setPen(pen)
            p.setBrush(QColor(rng.choice(["#F97316", "#EF4444", "#FFFFFF", "#FACC15"])))
            p.drawEllipse(QPointF(0, 0), 56, 22)
            p.drawPolygon(QPolygonF([QPointF(-48, 0), QPointF(-82, -22), QPointF(-82, 22)]))
            p.setBrush(QColor("#EF4444"))
            p.drawEllipse(QPointF(16, 0), 16, 12)
            p.restore()

    elif style in ("aviary", "butterfly_dome", "terrarium"):
        # Canopy branches + lush green leaves + colorful birds / butterflies / tree frogs!
        for by in (520, 1080, 1680, 2280):
            p.setPen(QPen(QColor("#5C3A21"), 24.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(0, by), QPointF(W, by + rng.uniform(-120, 120)))
        for _ in range(80):
            lx, ly = rng.uniform(30, W - 30), rng.uniform(180, H - 80)
            p.save()
            p.translate(lx, ly)
            p.rotate(rng.uniform(0, 360))
            p.setPen(pen)
            p.setBrush(_pick_green_decoy(rng, pal))
            p.drawEllipse(QPointF(0, 0), rng.uniform(42, 86), rng.uniform(22, 42))
            p.restore()
        for _ in range(44):
            cx, cy = rng.uniform(70, W - 70), rng.uniform(200, H - 140)
            r = rng.uniform(26, 48)
            p.setPen(pen)
            c1, c2 = QColor(rng.choice(pal)), QColor(rng.choice(pal))
            if style == "butterfly_dome":
                p.setBrush(c1)
                p.drawEllipse(QPointF(cx - r * 0.72, cy - r * 0.25), r * 0.72, r * 0.56)
                p.drawEllipse(QPointF(cx + r * 0.72, cy - r * 0.25), r * 0.72, r * 0.56)
                p.setBrush(c2)
                p.drawEllipse(QPointF(cx - r * 0.52, cy + r * 0.35), r * 0.48, r * 0.40)
                p.drawEllipse(QPointF(cx + r * 0.52, cy + r * 0.35), r * 0.48, r * 0.40)
                p.setBrush(QColor("#1E293B"))
                p.drawRoundedRect(QRectF(cx - 5, cy - r * 0.5, 10, r), 5, 5)
            elif style == "terrarium":
                # Bright rainforest dart frog / gecko
                p.setBrush(c1)
                p.drawEllipse(QPointF(cx, cy), r * 0.82, r * 0.62)
                p.setBrush(QColor("#FFFFFF"))
                p.drawEllipse(QPointF(cx - 12, cy - r * 0.42), 9, 9)
                p.drawEllipse(QPointF(cx + 12, cy - r * 0.42), 9, 9)
                p.setBrush(QColor("#111827"))
                p.drawEllipse(QPointF(cx - 12, cy - r * 0.42), 4.5, 4.5)
                p.drawEllipse(QPointF(cx + 12, cy - r * 0.42), 4.5, 4.5)
            else:
                # Colorful perched tropical parrot / toucan
                p.setBrush(c1)
                p.drawEllipse(QPointF(cx, cy), r * 0.68, r * 1.05)
                p.setBrush(c2)
                p.drawEllipse(QPointF(cx + r * 0.12, cy - r * 0.72), r * 0.48, r * 0.44)
                p.setBrush(QColor("#FACC15"))
                p.drawPolygon(QPolygonF([QPointF(cx + r * 0.45, cy - r * 0.84), QPointF(cx + r * 1.15, cy - r * 0.65),
                                         QPointF(cx + r * 0.45, cy - r * 0.52)]))

    # Rising bubble streams for aquatic tanks
    if style in ("jellyfish", "coral_reef", "kelp_forest", "penguin_ice"):
        p.setPen(QPen(QColor(255, 255, 255, 165), 3.0))
        p.setBrush(QColor(224, 242, 254, 65))
        for _ in range(55):
            br = rng.uniform(6, 22)
            p.drawEllipse(QPointF(rng.uniform(50, W - 50), rng.uniform(80, H - 80)), br, br)

    # Heavy architectural glass aquarium / conservatory frame mullions!
    frame_c = QColor("#0F172A" if dark else "#1E293B")
    p.setPen(QPen(frame_c, 22.0))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(12, 12, W - 24, H - 24))
    p.setPen(QPen(frame_c, 12.0))
    p.drawLine(0, 960, W, 960)
    p.drawLine(0, 1920, W, 1920)
    p.drawLine(W * 0.5, 0, W * 0.5, H)


# ------------------------------------------------------------------ 13. sports_stadium
def _render_sports_stadium(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    pen = QPen(QColor("#0F172A"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Arena Floodlight Towers + Diagonal Light Beams
    for lx in (170, 560, 1060, 1450):
        beam = QColor("#FEF9C3")
        beam.setAlpha(45)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(beam)
        p.drawPolygon(QPolygonF([QPointF(lx - 45, 70), QPointF(lx + 45, 70), QPointF(lx + 240, 960), QPointF(lx - 240, 960)]))
        p.setPen(pen)
        p.setBrush(QColor("#334155"))
        p.drawRoundedRect(QRectF(lx - 68, 28, 136, 54), 10, 10)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FEF08A"))
        for bx in (-42, -14, 14, 42):
            p.drawEllipse(QPointF(lx + bx, 55), 11, 11)

    # Central Glowing Stadium Scoreboard Banner
    p.setPen(QPen(QColor(spec["accent"]), 6.0))
    p.setBrush(QColor("#090D1A"))
    p.drawRoundedRect(QRectF(W * 0.22, 118, W * 0.56, 152), 16, 16)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#4ADE80"))
    p.drawRoundedRect(QRectF(W * 0.26, 146, 220, 94), 8, 8)
    p.setBrush(QColor("#FACC15"))
    p.drawRoundedRect(QRectF(W * 0.44, 146, 190, 94), 8, 8)
    p.setBrush(QColor("#EC4899"))
    p.drawRoundedRect(QRectF(W * 0.60, 146, 220, 94), 8, 8)

    # Tiered Stadium Bleachers packed with cheering colorful fan dots (y = 330..1080)
    for row_i in range(7):
        by = 340 + row_i * 102
        p.setPen(pen)
        p.setBrush(QColor("#1E293B" if row_i % 2 == 0 else "#334155"))
        p.drawRect(QRectF(0, by, W, 98))
        for fx in range(42, W - 24, 62):
            p.setBrush(QColor(rng.choice(pal)))
            p.drawEllipse(QPointF(fx, by + 68), 24, 24)
            p.setBrush(QColor(rng.choice(["#FDE68A", "#FDBA74", "#D97706", "#92400E"])))
            p.drawEllipse(QPointF(fx, by + 34), 16, 16)

    # Festive team pennants strung below bleachers
    _draw_bunting(p, W, 1085, 38, pal, pen, n_flags=16, flag_h=56)

    # Foreground Field / Court / Bowling Lanes / Concrete Skate Bowl + Dense Equipment Racks!
    surf = QColor(spec["surface"])
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(surf)
    p.drawRect(QRectF(0, 1120, W, H - 1120))
    # Field / lane stripes
    if style in ("soccer_pitch", "baseball"):
        for sy in range(1140, H, 160):
            p.setBrush(surf.lighter(115))
            p.drawRect(QRectF(0, sy, W, 80))
        p.setPen(QPen(QColor("#FFFFFF"), 8.0))
        p.drawLine(0, 1960, W, 1960)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(W * 0.5, 1960), 210, 210)
    elif style == "bowling":
        for lx in range(60, W, 210):
            p.setBrush(QColor("#D6A77A") if (lx // 210) % 2 == 0 else QColor("#C89262"))
            p.drawRect(QRectF(lx, 1140, 192, H - 1140))
    elif style == "basketball":
        p.setPen(QPen(QColor("#FFFFFF"), 8.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(80, 1200, W - 160, H - 1280))
        p.drawEllipse(QPointF(W * 0.5, 1980), 240, 240)
    elif style == "skatepark":
        # Concrete bowl curves & vibrant graffiti paint tags!
        for _ in range(18):
            p.setPen(Qt.PenStyle.NoPen)
            gc = QColor(rng.choice(pal))
            gc.setAlpha(135)
            p.setBrush(gc)
            p.drawEllipse(QPointF(rng.uniform(100, W - 100), rng.uniform(1200, H - 120)), rng.uniform(60, 140), rng.uniform(40, 90))

    # 4 packed equipment rack / gear tiers across the lower arena!
    for ry in (1520, 1960, 2400, 2790):
        x = 56.0
        while x < W - 125:
            c1, c2 = QColor(rng.choice(pal)), QColor(rng.choice(pal))
            p.setPen(pen)
            if style in ("skatepark", "surf_shack", "ski_lodge"):
                # Standing skateboards / snowboards / surfboards / skis!
                bw = rng.uniform(68, 96)
                bh = rng.uniform(210, 290)
                p.setBrush(c1)
                p.drawRoundedRect(QRectF(x, ry - bh, bw, bh), bw * 0.48, bw * 0.48)
                p.setBrush(c2)
                p.drawRect(QRectF(x + 8, ry - bh * 0.62, bw - 16, 44))
                _draw_star(p, x + bw * 0.5, ry - bh * 0.34, 22, 10, "#FEF08A", pen)
                x += bw + rng.uniform(14, 24)
            elif style == "bowling":
                if rng.random() < 0.55:
                    # Swirling neon bowling ball
                    br = rng.uniform(44, 56)
                    cx, cy = x + br + 6, ry - br
                    p.setBrush(c1)
                    p.drawEllipse(QPointF(cx, cy), br, br)
                    p.setBrush(QColor("#0F172A"))
                    for ox, oy in ((-10, -14), (10, -14), (0, 2)):
                        p.drawEllipse(QPointF(cx + ox, cy + oy), 6, 6)
                    x += br * 2 + rng.uniform(16, 26)
                else:
                    # Bowling pins cluster
                    for pi in range(3):
                        px = x + 16 + pi * 34
                        p.setBrush(QColor("#FFFFFF"))
                        p.drawEllipse(QPointF(px, ry - 48), 16, 48)
                        p.drawEllipse(QPointF(px, ry - 102), 11, 14)
                        p.setBrush(QColor("#EF4444"))
                        p.drawRect(QRectF(px - 10, ry - 86, 20, 8))
                    x += 126
            elif style == "esports_arena":
                # Neon gaming chair + glowing monitor pod
                cw = rng.uniform(140, 180)
                p.setBrush(QColor("#18181B"))
                p.drawRoundedRect(QRectF(x + 14, ry - 220, cw - 28, 175), 24, 24)
                p.setBrush(c1)
                p.drawRoundedRect(QRectF(x + 28, ry - 196, cw - 56, 128), 16, 16)
                p.setBrush(c2)
                p.drawRoundedRect(QRectF(x + 4, ry - 60, cw - 8, 56), 12, 12)
                x += cw + rng.uniform(18, 28)
            else:
                # Sports balls, helmets, trophies, jerseys & cones!
                kind = rng.choice(["ball", "helmet", "trophy", "cone"])
                if kind == "ball":
                    br = rng.uniform(40, 56)
                    cx, cy = x + br + 4, ry - br
                    p.setBrush(c1)
                    p.drawEllipse(QPointF(cx, cy), br, br)
                    p.drawLine(QPointF(cx - br, cy), QPointF(cx + br, cy))
                    p.drawArc(QRectF(cx - br * 0.55, cy - br, br * 1.1, br * 2), 0, 360 * 16)
                    x += br * 2 + rng.uniform(14, 24)
                elif kind == "helmet":
                    hw = rng.uniform(86, 114)
                    p.setBrush(c1)
                    p.drawChord(QRectF(x, ry - hw * 0.95, hw, hw * 1.1), 0, 210 * 16)
                    p.setBrush(c2)
                    p.drawRect(QRectF(x + hw * 0.35, ry - hw * 0.92, 18, hw * 0.52))
                    x += hw + rng.uniform(14, 22)
                elif kind == "trophy":
                    tw = 82.0
                    cx = x + tw * 0.5
                    p.setBrush(QColor("#FACC15"))
                    p.drawRoundedRect(QRectF(cx - 26, ry - 135, 52, 66), 12, 12)
                    p.drawRect(QRectF(cx - 10, ry - 70, 20, 42))
                    p.drawRect(QRectF(cx - 28, ry - 28, 56, 28))
                    x += tw + rng.uniform(14, 24)
                else:
                    cw = 84.0
                    p.setBrush(c1)
                    p.drawPolygon(QPolygonF([QPointF(x + 8, ry - 12), QPointF(x + cw - 8, ry - 12), QPointF(x + cw * 0.5, ry - 118)]))
                    p.setBrush(QColor("#FFFFFF"))
                    p.drawRect(QRectF(x + 24, ry - 66, cw - 48, 16))
                    p.setBrush(c1)
                    p.drawRect(QRectF(x, ry - 14, cw, 14))
                    x += cw + rng.uniform(12, 22)

        # Equipment rack rail bar
        p.setPen(pen)
        p.setBrush(QColor("#CBD5E1"))
        p.drawRoundedRect(QRectF(24, ry, W - 48, 22), 6, 6)


# ------------------------------------------------------------------ 14. garden_farm
def _render_garden_farm(p: QPainter, rng: random.Random, spec: dict[str, Any], W: int, H: int) -> None:
    _fill_vgrad(p, W, H, spec["bg_top"], spec["bg_bot"])
    pal = spec["palette"]
    surf = QColor(spec["surface"])
    pen = QPen(QColor("#1A2618"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    style = spec["prop_style"]

    # Bright sun + fluffy daytime clouds
    _draw_glow(p, 260, 170, 220, "#FEF08A", 115)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#FEF08A"))
    p.drawEllipse(QPointF(260, 170), 72, 72)
    for cx, cy, cw in ((680, 160, 250), (1240, 220, 290), (420, 310, 210)):
        _draw_cloud(p, cx, cy, cw, 85, QColor(255, 255, 255, 210))

    # Rolling horizon hill + Iconic Farm/Garden Focal Architecture!
    p.setPen(pen)
    p.setBrush(surf.lighter(120))
    hp = QPainterPath()
    hp.moveTo(0, 920)
    hp.cubicTo(W * 0.35, 580, W * 0.68, 760, W, 620)
    hp.lineTo(W, H)
    hp.lineTo(0, H)
    hp.closeSubpath()
    p.drawPath(hp)

    # Focal barn / Dutch windmill / glass greenhouse / stone villa on upper hill
    if style in ("tulip_windmill", "sunflower_farm"):
        # Spinning Dutch Windmill
        wx, wy = W * 0.72, 680.0
        p.setBrush(QColor("#B91C1C" if style == "tulip_windmill" else "#92400E"))
        p.drawPolygon(QPolygonF([QPointF(wx - 76, wy), QPointF(wx + 76, wy), QPointF(wx + 48, wy - 250), QPointF(wx - 48, wy - 250)]))
        p.setBrush(QColor("#1E293B"))
        p.drawChord(QRectF(wx - 54, wy - 304, 108, 108), 0, 180 * 16)
        # 4 Windmill lattice blades
        p.save()
        p.translate(wx, wy - 245)
        p.rotate(28)
        for k in range(4):
            p.rotate(90)
            p.setBrush(QColor("#FEF3C7"))
            p.drawRect(QRectF(-12, -195, 24, 195))
        p.restore()
    elif style == "botanical_glass":
        # Ornate Victorian glass conservatory dome
        gx, gy = W * 0.5, 690.0
        p.setBrush(QColor(224, 242, 254, 190))
        p.drawChord(QRectF(gx - 280, gy - 260, 560, 520), 0, 180 * 16)
        p.drawRect(QRectF(gx - 380, gy - 120, 760, 120))
        p.setPen(QPen(QColor("#FFFFFF"), 6.0))
        for rx in range(int(gx - 340), int(gx + 341), 85):
            p.drawLine(rx, int(gy - 120), rx, int(gy))
    elif style == "zen_garden":
        # Red Kyoto arched footbridge + pagoda silhouette
        px, py = W * 0.74, 650.0
        p.setBrush(QColor("#DC2626"))
        for tier in range(3):
            tw = 190 - tier * 36
            ty = py - tier * 76
            p.drawPolygon(QPolygonF([QPointF(px - tw, ty), QPointF(px + tw, ty), QPointF(px + tw * 0.65, ty - 44), QPointF(px - tw * 0.65, ty - 44)]))
            p.setBrush(QColor("#FFFBEB"))
            p.drawRect(QRectF(px - tw * 0.52, ty - 44, tw * 1.04, 44))
            p.setBrush(QColor("#DC2626"))
    else:
        # Classic Red Timber Barn + Silo
        bx, by = W * 0.28, 700.0
        p.setBrush(QColor("#E2E8F0"))
        p.drawRoundedRect(QRectF(bx + 150, by - 250, 88, 250), 38, 38)
        p.setBrush(QColor("#DC2626"))
        p.drawPolygon(QPolygonF([QPointF(bx - 140, by), QPointF(bx + 140, by), QPointF(bx + 140, by - 140),
                                 QPointF(bx + 90, by - 220), QPointF(bx, by - 260), QPointF(bx - 90, by - 220), QPointF(bx - 140, by - 140)]))
        p.setBrush(QColor("#FFFBEB"))
        p.drawRect(QRectF(bx - 52, by - 115, 104, 115))
        p.drawLine(QPointF(bx - 52, by - 115), QPointF(bx + 52, by))
        p.drawLine(QPointF(bx + 52, by - 115), QPointF(bx - 52, by))

    # White wooden picket fence across upper garden terrace
    fence_y = 755.0
    p.setPen(pen)
    p.setBrush(QColor("#FFFBEB" if style != "zen_garden" else "#92400E"))
    p.drawRect(QRectF(0, fence_y - 54, W, 14))
    p.drawRect(QRectF(0, fence_y - 22, W, 14))
    for fx in range(18, W, 56):
        p.drawPolygon(QPolygonF([QPointF(fx, fence_y), QPointF(fx + 28, fence_y), QPointF(fx + 28, fence_y - 76),
                                 QPointF(fx + 14, fence_y - 96), QPointF(fx, fence_y - 76)]))

    # 6 Sweeping Terraced Garden / Farm Crop Rows descending down the entire vertical frame!
    row_ys = [1040, 1380, 1720, 2060, 2400, 2760]
    for ri, ry in enumerate(row_ys):
        # Rich terraced soil / grass / raked sand bed
        rp = QPainterPath()
        rp.moveTo(0, H)
        rp.lineTo(0, ry - 48)
        rp.quadTo(W * 0.5, ry - 108 if ri % 2 == 0 else ry - 20, W, ry - 52)
        rp.lineTo(W, H)
        rp.closeSubpath()
        bed_c = surf.darker(102 + ri * 5) if style != "zen_garden" else QColor("#E7E5E4" if ri % 2 == 0 else "#D6D3D1")
        p.setPen(pen)
        p.setBrush(bed_c)
        p.drawPath(rp)

        # Packed themed crops, flowers, trees, veggies & garden props along this terrace!
        x = 58.0
        row_col = QColor(pal[ri % len(pal)])
        while x < W - 95:
            p.setPen(pen)
            ry_j = ry + rng.uniform(-24, 18)
            # Occasional charming garden props (beehives, harvest crates, watering cans, leafy bushes!)
            if style != "zen_garden" and rng.random() < 0.20:
                pk = rng.choice(["crate", "can", "bush", "hive"])
                if pk == "crate":
                    p.setBrush(QColor("#B45309"))
                    p.drawRoundedRect(QRectF(x, ry_j - 66, 98, 66), 6, 6)
                    for ox in (20, 48, 76):
                        p.setBrush(QColor(rng.choice(pal)))
                        p.drawEllipse(QPointF(x + ox, ry_j - 72), 16, 15)
                    x += 116
                elif pk == "can":
                    cc = QColor(rng.choice(pal))
                    p.setBrush(cc)
                    p.drawRoundedRect(QRectF(x + 12, ry_j - 72, 62, 72), 10, 10)
                    p.drawPolygon(QPolygonF([QPointF(x + 72, ry_j - 34), QPointF(x + 106, ry_j - 78), QPointF(x + 114, ry_j - 66), QPointF(x + 72, ry_j - 18)]))
                    x += 126
                elif pk == "hive":
                    p.setBrush(QColor("#FACC15"))
                    for hi_y, hi_w in ((0, 76), (26, 66), (52, 52)):
                        p.drawRoundedRect(QRectF(x + (80 - hi_w) * 0.5, ry_j - 30 - hi_y, hi_w, 28), 14, 14)
                    p.setBrush(QColor("#451A03"))
                    p.drawEllipse(QPointF(x + 40, ry_j - 42), 10, 12)
                    x += 98
                else:
                    p.setBrush(_pick_green_decoy(rng, pal))
                    p.drawChord(QRectF(x, ry_j - 78, 114, 156), 0, 180 * 16)
                    for ox, oy in ((28, -28), (58, -46), (86, -24)):
                        p.setBrush(QColor(rng.choice(pal)))
                        p.drawEllipse(QPointF(x + ox, ry_j + oy), 10, 10)
                    x += 124
                continue

            if style == "sunflower_farm":
                sx = x + 46
                sh_f = rng.uniform(135, 235)
                p.setPen(QPen(_pick_green_decoy(rng, pal), 12.0))
                p.drawLine(QPointF(sx, ry_j), QPointF(sx, ry_j - sh_f))
                p.setPen(pen)
                p.setBrush(_pick_green_decoy(rng, pal))
                p.drawEllipse(QPointF(sx - 24, ry_j - sh_f * 0.45), 26, 13)
                p.drawEllipse(QPointF(sx + 24, ry_j - sh_f * 0.62), 26, 13)
                # Golden petals + dark seed center
                p.setBrush(QColor("#FACC15"))
                for k in range(10):
                    ang = math.radians(k * 36)
                    p.drawEllipse(QPointF(sx + math.cos(ang) * 32, ry_j - sh_f + math.sin(ang) * 32), 15, 15)
                p.setBrush(QColor("#451A03"))
                p.drawEllipse(QPointF(sx, ry_j - sh_f), 24, 24)
                x += rng.uniform(96, 132)

            elif style == "pumpkin_patch":
                pr = rng.uniform(42, 64)
                cx = x + pr + 8
                pc = QColor(rng.choice(["#F97316", "#EA580C", "#F59E0B", "#22C55E", "#84CC16", "#FEF3C7"]))
                p.setBrush(QColor("#15803D"))
                p.drawRoundedRect(QRectF(cx - 8, ry - pr * 1.45, 16, 26), 5, 5)
                p.setBrush(pc)
                p.drawEllipse(QPointF(cx - pr * 0.42, ry - pr * 0.68), pr * 0.62, pr * 0.68)
                p.drawEllipse(QPointF(cx + pr * 0.42, ry - pr * 0.68), pr * 0.62, pr * 0.68)
                p.drawEllipse(QPointF(cx, ry - pr * 0.68), pr * 0.56, pr * 0.72)
                x += pr * 2 + rng.uniform(16, 28)

            elif style == "tulip_windmill":
                # Bold color-blocked Dutch tulips with leafy green stalks
                tx = x + 36
                th = rng.uniform(110, 168)
                p.setPen(QPen(_pick_green_decoy(rng, pal), 8.0))
                p.drawLine(QPointF(tx, ry), QPointF(tx, ry - th))
                p.setPen(pen)
                p.setBrush(_pick_green_decoy(rng, pal))
                p.drawEllipse(QPointF(tx - 16, ry - th * 0.42), 18, 9)
                p.setBrush(row_col if rng.random() < 0.75 else QColor(rng.choice(pal)))
                p.drawChord(QRectF(tx - 24, ry - th - 26, 48, 52), 180 * 16, 180 * 16)
                p.drawPolygon(QPolygonF([QPointF(tx - 24, ry - th), QPointF(tx - 12, ry - th - 22), QPointF(tx, ry - th),
                                         QPointF(tx + 12, ry - th - 22), QPointF(tx + 24, ry - th)]))
                x += rng.uniform(66, 90)

            elif style == "vineyard":
                # Wooden trellis post + lush leafy grapevines + plump grape clusters
                vx = x + 58
                p.setBrush(QColor("#78350F"))
                p.drawRect(QRectF(vx - 8, ry - 175, 16, 175))
                p.setBrush(_pick_green_decoy(rng, pal))
                for ox in (-36, 0, 36):
                    p.drawEllipse(QPointF(vx + ox, ry - 155), 34, 28)
                gc = QColor("#7E22CE" if rng.random() < 0.65 else "#84CC16")
                p.setBrush(gc)
                for ox, oy in ((-14, -118), (0, -118), (14, -118), (-7, -104), (7, -104), (0, -90)):
                    p.drawEllipse(QPointF(vx + ox, ry + oy), 10, 10)
                x += rng.uniform(118, 148)

            elif style == "lavender_hills":
                lx = x + 28
                lh = rng.uniform(110, 165)
                p.setPen(QPen(_pick_green_decoy(rng, pal), 7.0))
                p.drawLine(QPointF(lx, ry), QPointF(lx, ry - lh))
                p.setPen(pen)
                lc = QColor(rng.choice(["#8B5CF6", "#A855F7", "#C084FC", "#7C3AED"]))
                p.setBrush(lc)
                for by_l in range(0, 62, 16):
                    p.drawEllipse(QPointF(lx, ry - lh + by_l), 14, 11)
                x += rng.uniform(54, 78)

            elif style == "zen_garden":
                # Mossy boulders, pruned bonsai pine trees & stone lanterns
                zx = x + 68
                if rng.random() < 0.52:
                    p.setBrush(QColor("#5C3A21"))
                    p.drawRect(QRectF(zx - 12, ry - 120, 24, 120))
                    p.setBrush(_pick_green_decoy(rng, pal))
                    p.drawEllipse(QPointF(zx - 32, ry - 115), 44, 24)
                    p.drawEllipse(QPointF(zx + 32, ry - 135), 44, 24)
                    p.drawEllipse(QPointF(zx, ry - 160), 50, 26)
                else:
                    p.setBrush(QColor("#78716C"))
                    p.drawEllipse(QPointF(zx, ry - 38), 54, 38)
                    p.setBrush(_pick_green_decoy(rng, pal))
                    p.drawChord(QRectF(zx - 46, ry - 74, 92, 46), 0, 180 * 16)
                x += rng.uniform(138, 176)

            else:  # orchard & botanical_glass (lush fruit trees, berry bushes & blooms!)
                ox = x + 66
                orad = rng.uniform(52, 78)
                p.setBrush(QColor("#78350F"))
                p.drawRect(QRectF(ox - 14, ry - 96, 28, 96))
                p.setBrush(_pick_green_decoy(rng, pal))
                p.drawEllipse(QPointF(ox, ry - 125), orad, orad * 0.85)
                p.drawEllipse(QPointF(ox - orad * 0.45, ry - 108), orad * 0.62, orad * 0.56)
                p.drawEllipse(QPointF(ox + orad * 0.45, ry - 108), orad * 0.62, orad * 0.56)
                # Bright fruits or exotic blossoms dotted in canopy
                fc = QColor(rng.choice(pal))
                for _ in range(5):
                    p.setBrush(fc)
                    p.drawEllipse(QPointF(ox + rng.uniform(-orad * 0.65, orad * 0.65),
                                          ry - 125 + rng.uniform(-orad * 0.55, orad * 0.45)), 11, 11)
                x += orad * 2 + rng.uniform(16, 30)


# ------------------------------------------------------------------ Public Archetype Dispatch & API
_ARCHETYPE_RENDERERS: dict[str, Callable[[QPainter, random.Random, dict[str, Any], int, int], None]] = {
    "shelf_shop": _render_shelf_shop,
    "market_aisle": _render_market_aisle,
    "nature_biome": _render_nature_biome,
    "beach_water": _render_beach_water,
    "arcade_tech": _render_arcade_tech,
    "bakery_food": _render_bakery_food,
    "library_castle": _render_library_castle,
    "city_skyline": _render_city_skyline,
    "festival_crowd": _render_festival_crowd,
    "cosmic_galaxy": _render_cosmic_galaxy,
    "cozy_room": _render_cozy_room,
    "aquarium_zoo": _render_aquarium_zoo,
    "sports_stadium": _render_sports_stadium,
    "garden_farm": _render_garden_farm,
}


def render_world_bgr(scene_id: str, seed: int, width: int = CANON_W, height: int = CANON_H) -> np.ndarray:
    """Render any world from WORLD_BY_ID into a crisp (height, width, 3) uint8 BGR numpy array."""
    spec = WORLD_BY_ID.get(scene_id)
    if spec is None:
        spec = WORLD_SPECS[0]
    rng = random.Random(int(seed))
    w = max(64, int(width))
    h = max(64, int(height))

    img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if w != CANON_W or h != CANON_H:
        p.scale(w / float(CANON_W), h / float(CANON_H))

    renderer = _ARCHETYPE_RENDERERS.get(spec["archetype"], _render_shelf_shop)
    renderer(p, rng, spec, CANON_W, CANON_H)
    p.end()
    return _qimage_to_bgr(img)
