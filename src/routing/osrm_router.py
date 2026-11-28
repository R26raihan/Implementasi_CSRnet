"""
OSRM Dynamic Routing & Haversine Crowd Avoidance Engine
=======================================================
Mengimplementasikan logika penentuan rute dinamis sesuai BAB III (Sub-bab 3.4.3 & 3.4.5,
Gambar 3.12, 3.13, dan 3.15) serta BAB IV (Sub-bab 4.5):
1. Deteksi node kamera terblokir (okupansi ROI >= 50%).
2. Permintaan rute awal ke OSRM (GeoJSON).
3. Validasi jarak setiap titik rute terhadap node terblokir menggunakan rumus Haversine (R <= 50 m).
4. Jika ditemukan segmen berbahaya (unsafe_segments), memicu peralihan arus otomatis (detour)
   yang menghindari seluruh node kerumunan demo dan mengembalikan GeoJSON rute utama (merah)
   serta rute alternatif (hijau).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import requests

from config.paths import (
    CAMERA_LOCATIONS,
    HAVERSINE_DANGER_RADIUS_M,
    OCCUPANCY_THRESHOLD_PCT,
    OSRM_BASE_URL,
)

logger = logging.getLogger("OSRMRouter")

EARTH_RADIUS_M = 6_371_000.0


@dataclass
class BlockedNode:
    cam_id: str
    latitude: float
    longitude: float
    crowd_count: float
    c_max: float
    occupancy_pct: float
    status: str = "TERPADATI_DEMO"
    radius_m: float = HAVERSINE_DANGER_RADIUS_M

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Menghitung jarak great-circle (meter) antara dua titik koordinat GPS (lat, lon)."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_M * c


def extract_blocked_nodes(
    predictions: Dict[str, Dict[str, Any]],
    threshold_occupancy_pct: float = OCCUPANCY_THRESHOLD_PCT,
    danger_radius_m: float = HAVERSINE_DANGER_RADIUS_M,
) -> List[BlockedNode]:
    """
    Langkah 1 (Gambar 3.15):
    Menyaring kamera aktif dengan persentase okupansi >= threshold (default 50%)
    menjadi daftar BlockedNode.
    """
    blocked: List[BlockedNode] = []
    for cam_id, data in predictions.items():
        if cam_id not in CAMERA_LOCATIONS:
            continue
        lat, lon = CAMERA_LOCATIONS[cam_id]
        occupancy_pct = float(data.get("occupancy_pct", 0.0))
        crowd_count = float(data.get("csrnet_count") or data.get("predicted_count") or 0.0)
        c_max = float(data.get("c_max", 0.0))

        if occupancy_pct >= threshold_occupancy_pct:
            status = "KRITIS_TERBLOKIR" if occupancy_pct >= 80.0 else "TERPADATI_DEMO"
            blocked.append(
                BlockedNode(
                    cam_id=cam_id,
                    latitude=lat,
                    longitude=lon,
                    crowd_count=round(crowd_count, 1),
                    c_max=round(c_max, 1),
                    occupancy_pct=round(occupancy_pct, 2),
                    status=status,
                    radius_m=danger_radius_m,
                )
            )
    return blocked


def _offset_latlon(lat: float, lon: float, north_m: float, east_m: float) -> Tuple[float, float]:
    """Geser koordinat (lat, lon) sejauh meter ke utara dan timur untuk membentuk waypoint detour."""
    d_lat = north_m / EARTH_RADIUS_M
    d_lon = east_m / (EARTH_RADIUS_M * max(1e-6, math.cos(math.radians(lat))))
    return lat + math.degrees(d_lat), lon + math.degrees(d_lon)


def _format_route_payload(route: Dict[str, Any], color: str, label: str) -> Dict[str, Any]:
    coords_lonlat = route.get("geometry", {}).get("coordinates", [])
    return {
        "label": label,
        "color": color,
        "distance_m": round(float(route.get("distance", 0.0)), 1),
        "duration_s": round(float(route.get("duration", 0.0)), 1),
        "geometry": {
            "type": "LineString",
            "coordinates": coords_lonlat,
        },
        "points_latlon": [[pt[1], pt[0]] for pt in coords_lonlat],
    }


def _find_unsafe_segments(
    route: Dict[str, Any],
    blocked_nodes: List[BlockedNode],
    threshold_distance_m: float,
) -> List[Dict[str, Any]]:
    """
    Langkah 3 (Gambar 3.15):
    Memvalidasi setiap titik rute terhadap seluruh blocked_nodes menggunakan Haversine.
    """
    unsafe: List[Dict[str, Any]] = []
    coords_lonlat = route.get("geometry", {}).get("coordinates", [])

    for idx, coord in enumerate(coords_lonlat):
        lon, lat = float(coord[0]), float(coord[1])
        for node in blocked_nodes:
            dist_m = haversine_distance_m(lat, lon, node.latitude, node.longitude)
            if dist_m <= threshold_distance_m:
                unsafe.append(
                    {
                        "point_index": idx,
                        "latitude": lat,
                        "longitude": lon,
                        "blocked_cam_id": node.cam_id,
                        "distance_m": round(dist_m, 2),
                    }
                )
                break
    return unsafe


class OSRMDynamicRouter:
    """Klien routing dinamis OSRM dengan penghindaran area kerumunan massa."""

    def __init__(
        self,
        base_url: str = OSRM_BASE_URL,
        timeout_sec: float = 8.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def _query_osrm(
        self,
        waypoints_latlon: List[Tuple[float, float]],
        alternatives: bool = True,
        exclude: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        coord_str = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in waypoints_latlon)
        url = f"{self.base_url}/route/v1/driving/{coord_str}"
        params: Dict[str, str] = {
            "overview": "full",
            "geometries": "geojson",
            "alternatives": "true" if alternatives else "false",
            "steps": "false",
        }
        if exclude:
            params["exclude"] = exclude

        resp = requests.get(url, params=params, timeout=self.timeout_sec)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("code") != "Ok":
            raise RuntimeError(f"OSRM error: {payload.get('message', payload.get('code'))}")
        return payload.get("routes", [])

    def compute_safe_route(
        self,
        start_lat: float,
        start_lon: float,
        end_lat: float,
        end_lon: float,
        blocked_nodes: List[BlockedNode],
        threshold_distance_m: float = HAVERSINE_DANGER_RADIUS_M,
    ) -> Dict[str, Any]:
        """
        Menjalankan algoritma penuh Peralihan Arus Lalu Lintas Otomatis (Gambar 3.15).
        """
        routes = self._query_osrm([(start_lat, start_lon), (end_lat, end_lon)], alternatives=True)
        if not routes:
            raise RuntimeError("OSRM tidak mengembalikan rute untuk koordinat tersebut.")

        primary_route = routes[0]
        unsafe_segments = _find_unsafe_segments(primary_route, blocked_nodes, threshold_distance_m)

        # Skenario Normal: rute utama tidak melintasi radius node terblokir
        if not unsafe_segments:
            return {
                "status_rute": "AMAN",
                "detour_active": False,
                "threshold_distance_m": threshold_distance_m,
                "warning_nodes": [n.to_dict() for n in blocked_nodes],
                "unsafe_segments": [],
                "primary_route": _format_route_payload(primary_route, color="green", label="Rute Utama (Aman)"),
                "alternative_route": None,
            }

        # Skenario Demo / Terblokir: cari rute alternatif yang sepenuhnya bebas dari blocked_nodes
        chosen_alt: Optional[Dict[str, Any]] = None

        # 1) Cek alternatif bawaan dari OSRM terlebih dahulu
        for cand in routes[1:]:
            if not _find_unsafe_segments(cand, blocked_nodes, threshold_distance_m):
                chosen_alt = cand
                break

        # 2) Jika alternatif bawaan masih melewati area terblokir, buat detour waypoint memutar
        if chosen_alt is None and unsafe_segments:
            blocked_ids = {seg["blocked_cam_id"] for seg in unsafe_segments}
            target_node = next((n for n in blocked_nodes if n.cam_id in blocked_ids), blocked_nodes[0])

            # Coba detour ke arah Timur, Barat, Utara, Selatan dengan radius bertingkat
            candidate_routes: List[Dict[str, Any]] = []
            for offset_m in (550.0, 950.0, 1400.0):
                for dn, de in (
                    (0.0, offset_m),
                    (0.0, -offset_m),
                    (offset_m, 0.0),
                    (-offset_m, 0.0),
                ):
                    via_lat, via_lon = _offset_latlon(target_node.latitude, target_node.longitude, dn, de)
                    try:
                        detour_routes = self._query_osrm(
                            [(start_lat, start_lon), (via_lat, via_lon), (end_lat, end_lon)],
                            alternatives=False,
                        )
                    except Exception as exc:
                        logger.debug("Detour query gagal (via %.5f, %.5f): %s", via_lat, via_lon, exc)
                        continue

                    for dr in detour_routes:
                        if not _find_unsafe_segments(dr, blocked_nodes, threshold_distance_m):
                            candidate_routes.append(dr)

                if candidate_routes:
                    break

            if candidate_routes:
                # Pilih rute alternatif terpendek/tercepat yang benar-benar aman
                chosen_alt = min(candidate_routes, key=lambda r: float(r.get("duration", float("inf"))))

        return {
            "status_rute": "DIBLOKIR_DEMO",
            "detour_active": True,
            "threshold_distance_m": threshold_distance_m,
            "warning_nodes": [n.to_dict() for n in blocked_nodes],
            "unsafe_segments": unsafe_segments,
            "primary_route": _format_route_payload(
                primary_route,
                color="red",
                label="Rute Utama (Terblokir Kerumunan)",
            ),
            "alternative_route": (
                _format_route_payload(
                    chosen_alt,
                    color="green",
                    label="Rute Alternatif (Aman / Detour)",
                )
                if chosen_alt is not None
                else None
            ),
        }
