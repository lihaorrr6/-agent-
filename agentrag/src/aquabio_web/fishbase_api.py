from __future__ import annotations

import hashlib
import re
from typing import Any

import requests

FISHBASE_SEARCH_URL = "https://fishbase.de/api/v1/species"
FISHBASE_SPECIES_URL = "https://fishbase.de/api/v1/species/{species_id}"
EOL_SEARCH_URL = "https://eol.org/api/search/1.0.json"
EOL_PAGES_URL = "https://eol.org/api/pages/1.0/{page_id}.json"
HEADERS = {
    "User-Agent": (
        "AquaBio-AgentRAG/1.0 "
        "(local research assistant; FishBase evidence retrieval)"
    ),
}


def search_fishbase(
    query: str,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Search FishBase for marine species information.

    Returns structured evidence rows compatible with the MRAG retrieval format.
    """
    try:
        response = requests.get(
            FISHBASE_SEARCH_URL,
            params={"q": query, "limit": max(5, top_k)},
            headers=HEADERS,
            timeout=(8, 25),
        )
        response.raise_for_status()
        species_list = response.json().get("data", [])
    except Exception:
        return []

    rows = []
    for rank, species in enumerate(species_list[:top_k], start=1):
        try:
            species_id = species.get("SpecCode") or species.get("id")
            detail = requests.get(
                FISHBASE_SPECIES_URL.format(species_id=species_id),
                headers=HEADERS,
                timeout=(8, 25),
            ).json().get("data", [{}])[0] if species_id else {}
        except Exception:
            detail = {}

        parts = []

        # Basic info
        sci_name = species.get("Genus", "") + " " + species.get("Species", "")
        common = species.get("FBname", "") or detail.get("FBname", "")
        if sci_name.strip():
            parts.append(f"学名: {sci_name.strip()}")
        if common:
            parts.append(f"通用名: {common}")

        # Ecology / habitat
        depth_min = detail.get("DepthRangeShallow")
        depth_max = detail.get("DepthRangeDeep")
        if depth_min or depth_max:
            parts.append(
                f"深度范围: {depth_min or '?'} - {depth_max or '?'} m"
            )

        # Length / weight
        max_length = detail.get("Length")
        max_weight = detail.get("Weight")
        if max_length:
            parts.append(f"最大体长: {max_length} cm")
        if max_weight:
            parts.append(f"最大体重: {max_weight} g")

        # Importance / fishery
        importance = detail.get("Importance", "")
        if importance:
            parts.append(f"渔业重要性: {importance}")

        # Vulnerability / resilience
        vulnerability = detail.get("Vulnerability")
        resilience = detail.get("Resilience", "")
        if vulnerability:
            parts.append(f"脆弱性指数: {vulnerability}")
        if resilience:
            parts.append(f"恢复力: {resilience}")

        # Trophic level / diet
        trophic = detail.get("DietTroph")
        se_trophic = detail.get("DietSeTroph")
        if trophic:
            parts.append(f"营养级: {trophic}")
        if se_trophic:
            parts.append(f"营养级标准误: {se_trophic}")

        # Aquaculture / disease notes
        used_in_aqua = detail.get("UsedinAquaculture", "")
        if used_in_aqua:
            parts.append(f"水产养殖用途: {used_in_aqua}")

        # Distribution
        distribution = detail.get("Distribution", "")
        if distribution:
            parts.append(f"分布: {distribution[:300]}")

        # Biology / ecology
        biology = detail.get("Biology", "")
        if biology:
            parts.append(f"生物学: {biology[:400]}")

        # Diagnostic features
        diagnosis = detail.get("Diagnosis", "")
        if diagnosis:
            parts.append(f"鉴别特征: {diagnosis[:300]}")

        # FAO areas
        fao_areas = detail.get("FAO", "")
        if fao_areas:
            parts.append(f"FAO渔区: {fao_areas}")

        # Countries
        countries = detail.get("Countries", "")
        if countries:
            parts.append(f"分布国家: {countries[:200]}")

        content = "\n".join(parts)
        if not content:
            continue

        digest = hashlib.sha256(
            f"fishbase_{species_id}|{content}".encode("utf-8")
        ).hexdigest()[:12]

        rows.append(
            {
                "id": f"web_fishbase_{digest}",
                "content": content,
                "semantic_similarity": max(0.15, 1.0 - rank * 0.12),
                "final_score": max(0.15, 1.0 - rank * 0.12),
                "metadata": {
                    "source_type": "web_knowledge",
                    "retrieval_source": "fishbase_api",
                    "title": (
                        sci_name.strip() or common or query
                    ),
                    "source_page": (
                        f"https://fishbase.de/summary/{species_id}"
                        if species_id
                        else "https://fishbase.de"
                    ),
                    "search_query": query,
                    "rank": rank,
                },
            }
        )
    return rows


def search_eol(
    query: str,
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Search Encyclopedia of Life for species data.

    Returns structured evidence rows.
    """
    try:
        search_resp = requests.get(
            EOL_SEARCH_URL,
            params={
                "q": query,
                "page": 1,
                "exact": "false",
            },
            headers=HEADERS,
            timeout=(8, 25),
        )
        search_resp.raise_for_status()
        results = search_resp.json().get("results", [])[:top_k]
    except Exception:
        return []

    rows = []
    for rank, result in enumerate(results, start=1):
        page_id = result.get("id")
        title = result.get("title", query)
        if not page_id:
            continue
        try:
            page_resp = requests.get(
                EOL_PAGES_URL.format(page_id=page_id),
                params={
                    "taxonomy": "true",
                    "images_per_page": 0,
                    "texts_per_page": 0,
                    "subjects": "overview",
                    "details": "true",
                },
                headers=HEADERS,
                timeout=(8, 25),
            )
            page_resp.raise_for_status()
            page_data = page_resp.json()
        except Exception:
            continue

        parts = []
        taxon = page_data.get("taxonConcepts", [])
        if taxon:
            parts.append(
                "分类: "
                + "; ".join(
                    t.get("scientificName", "")
                    for t in taxon[:3]
                    if t.get("scientificName")
                )
            )
        for data_obj in page_data.get(
            "taxonConcept", []
        ) + page_data.get("dataObjects", []):
            desc = data_obj.get("description", "")
            if desc:
                cleaned = re.sub(r"<[^>]+>", " ", desc)
                cleaned = re.sub(r"\s+", " ", cleaned).strip()
                if len(cleaned) > 50:
                    parts.append(cleaned[:500])
                    break
        if not parts:
            parts.append(
                result.get("content", result.get("title", ""))[:500]
            )
        content = "\n".join(parts)
        if not content.strip():
            continue

        digest = hashlib.sha256(
            f"eol_{page_id}|{content}".encode("utf-8")
        ).hexdigest()[:12]
        rows.append(
            {
                "id": f"web_eol_{digest}",
                "content": content,
                "semantic_similarity": max(0.1, 1.0 - rank * 0.15),
                "final_score": max(0.1, 1.0 - rank * 0.15),
                "metadata": {
                    "source_type": "web_knowledge",
                    "retrieval_source": "eol_api",
                    "title": title,
                    "source_page": f"https://eol.org/pages/{page_id}",
                    "search_query": query,
                    "rank": rank,
                },
            }
        )
    return rows


FISHERY_MARKERS = (
    # Disease / health
    "疾病", "病", "感染", "寄生虫", "白点", "烂尾", "发白", "溃烂",
    "治疗", "用药", "防治", "预防", "症状", "诊断", "病原",
    "disease", "infection", "parasite", "treat",
    # Aquaculture / farming
    "养殖", "饲料", "水质", "密度", "孵化", "育苗", "投喂",
    "放养", "增氧", "水温", "盐度", "溶氧", "氨氮",
    "aquaculture", "farming", "feed", "water quality",
    # Fishery / economy
    "捕捞", "产量", "价格", "市场", "经济", "渔业",
    "fishery", "catch", "yield", "harvest",
    # Chinese coastal species
    "中国近海", "近海", "沿海", "南海", "东海", "黄海", "渤海",
    "大黄鱼", "带鱼", "鲳鱼", "石斑鱼", "鲍鱼", "牡蛎", "蛤蜊",
    "对虾", "梭子蟹", "真鲷", "黑鲷", "鲈鱼", "牙鲆",
)


def needs_fishery_research(query: str) -> bool:
    """Check if query triggers fishery/disease/aquaculture research."""
    lowered = query.casefold()
    return any(marker in lowered for marker in FISHERY_MARKERS)


def fishery_web_search(
    query: str,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Combine FishBase + Wikipedia search for fishery questions.

    Falls back gracefully if APIs are unreachable.
    """
    from aquabio_web.web_knowledge import search_wikipedia

    rows: list[dict[str, Any]] = []

    # Try FishBase first
    fishbase_rows = search_fishbase(query, top_k=2)
    rows.extend(fishbase_rows)

    # Try EOL
    eol_rows = search_eol(query, top_k=2)
    rows.extend(eol_rows)

    # Always fall back to Wikipedia
    wiki_rows, _ = search_wikipedia(
        query, focus=query, top_k=max(2, top_k - len(rows))
    )
    rows.extend(wiki_rows)

    # Deduplicate by content hash
    seen = set()
    deduped = []
    for row in rows:
        key = row.get("id", "")
        if key not in seen:
            seen.add(key)
            deduped.append(row)
    return deduped[:top_k]
