"""
Module vận hành Realtime (Live Operations) cho hệ thống xe đạp công cộng PT05.
- Nguồn 1: Open-Meteo API (thời tiết thực tế & dự báo 48 giờ, miễn phí, không cần API key).
- Nguồn 2: Capital Bikeshare GBFS Live Feed (trạng thái ~750+ trạm xe thật tại Washington D.C.).
- Thuật toán ghép cặp điều phối xe tải (Haversine Nearest-Neighbor Rebalancing):
  tự động ghép trạm đang đầy bến (thừa xe) với trạm đang cạn xe gần nhất để xuất lệnh điều phối.
- Có cơ chế dự phòng Offline tự động nếu máy không có kết nối mạng (tránh lỗi khi thi).
"""

from __future__ import annotations

import json
import math
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

CITIES: Dict[str, Dict[str, Any]] = {
    "Washington D.C. (Capital Bikeshare - Live)": {
        "lat": 38.9072,
        "lon": -77.0369,
        "tz": "America/New_York",
        "has_gbfs": True,
        "short_name": "Washington D.C.",
    },
    "Hà Nội (Thời tiết Live + Mô phỏng trạm)": {
        "lat": 21.0285,
        "lon": 105.8542,
        "tz": "Asia/Bangkok",
        "has_gbfs": False,
        "short_name": "Hà Nội",
    },
    "TP. Hồ Chí Minh (Thời tiết Live + Mô phỏng trạm)": {
        "lat": 10.7769,
        "lon": 106.7009,
        "tz": "Asia/Bangkok",
        "has_gbfs": False,
        "short_name": "TP. Hồ Chí Minh",
    },
}

GBFS_INFO_URL = "https://gbfs.capitalbikeshare.com/gbfs/en/station_information.json"
GBFS_STATUS_URL = "https://gbfs.capitalbikeshare.com/gbfs/en/station_status.json"


def _fetch_json(url: str, timeout: int = 8) -> dict:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "BikeSharePT05-AcademicDemo/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def map_wmo_to_weathersit(wmo_code: int) -> Tuple[int, str]:
    """Quy đổi mã thời tiết chuẩn WMO sang thang weathersit_clean (1, 2, 3) của UCI."""
    if wmo_code in (0, 1):
        return 1, "Quang đãng / Ít mây"
    if wmo_code in (2, 3, 45, 48):
        return 2, "Sương mù / Nhiều mây"
    return 3, "Mưa / Giông / Tuyết"


def _month_to_season(month: int) -> int:
    if month in (12, 1, 2):
        return 1
    if month in (3, 4, 5):
        return 2
    if month in (6, 7, 8):
        return 3
    return 4


def fetch_live_weather_48h(city_key: str) -> Tuple[pd.DataFrame, Dict[str, Any], bool]:
    """
    Lấy dự báo thời tiết 48 giờ từ Open-Meteo (Live).
    Trả về: (df_weather_48h, current_info, is_live).
    """
    cfg = CITIES[city_key]
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={cfg['lat']}&longitude={cfg['lon']}"
        f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
        f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
        f"&forecast_days=3&timezone=auto"
    )
    try:
        raw = _fetch_json(url, timeout=7)
        hr_data = raw["hourly"]
        df_w = pd.DataFrame(
            {
                "datetime": pd.to_datetime(hr_data["time"]),
                "temp_c": pd.to_numeric(hr_data["temperature_2m"], errors="coerce"),
                "hum_pct": pd.to_numeric(hr_data["relative_humidity_2m"], errors="coerce"),
                "windspeed_kmh": pd.to_numeric(hr_data["wind_speed_10m"], errors="coerce"),
                "wmo_code": pd.to_numeric(pd.Series(hr_data["weather_code"]), errors="coerce").fillna(1).astype(int),
            }
        )
        cur = raw.get("current", {})
        cur_time_str = cur.get("time")
        if cur_time_str:
            cur_floor = pd.to_datetime(cur_time_str).floor("h")
            df_w = df_w[df_w["datetime"] >= cur_floor].head(48).reset_index(drop=True)
        else:
            df_w = df_w.head(48).reset_index(drop=True)

        mapped = df_w["wmo_code"].map(map_wmo_to_weathersit)
        df_w["weathersit_clean"] = [m[0] for m in mapped]
        df_w["weather_label"] = [m[1] for m in mapped]

        cur_wmo = int(cur.get("weather_code", df_w["wmo_code"].iloc[0]))
        cur_ws, cur_wlbl = map_wmo_to_weathersit(cur_wmo)
        current_info = {
            "time": cur.get("time", df_w["datetime"].iloc[0].strftime("%Y-%m-%d %H:%M")),
            "temp_c": float(cur.get("temperature_2m", df_w["temp_c"].iloc[0])),
            "hum_pct": float(cur.get("relative_humidity_2m", df_w["hum_pct"].iloc[0])),
            "windspeed_kmh": float(cur.get("wind_speed_10m", df_w["windspeed_kmh"].iloc[0])),
            "weathersit_clean": cur_ws,
            "weather_label": cur_wlbl,
            "city": cfg["short_name"],
            "source": "Open-Meteo Live API",
        }
        return df_w, current_info, True
    except Exception:
        # Chế độ dự phòng ngoại tuyến nếu phòng thi không có Internet
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        times = [now + timedelta(hours=i) for i in range(48)]
        hrs = np.array([t.hour for t in times])
        base_temp = 26.0 if not cfg["has_gbfs"] else 19.0
        temps = base_temp + 4.5 * np.sin(2 * np.pi * (hrs - 9) / 24.0)
        hums = np.clip(68.0 - 12.0 * np.sin(2 * np.pi * (hrs - 9) / 24.0), 35, 92)
        winds = np.full(48, 11.5)
        wmo = np.where((hrs >= 16) & (hrs <= 18), 2, 1)
        df_w = pd.DataFrame(
            {
                "datetime": pd.to_datetime(times),
                "temp_c": np.round(temps, 1),
                "hum_pct": np.round(hums, 0),
                "windspeed_kmh": winds,
                "wmo_code": wmo,
            }
        )
        mapped = df_w["wmo_code"].map(map_wmo_to_weathersit)
        df_w["weathersit_clean"] = [m[0] for m in mapped]
        df_w["weather_label"] = [m[1] for m in mapped]
        current_info = {
            "time": now.strftime("%Y-%m-%d %H:%M"),
            "temp_c": float(df_w["temp_c"].iloc[0]),
            "hum_pct": float(df_w["hum_pct"].iloc[0]),
            "windspeed_kmh": float(df_w["windspeed_kmh"].iloc[0]),
            "weathersit_clean": int(df_w["weathersit_clean"].iloc[0]),
            "weather_label": str(df_w["weather_label"].iloc[0]),
            "city": cfg["short_name"],
            "source": "Mô phỏng Offline (Không có kết nối Internet)",
        }
        return df_w, current_info, False


def build_model_features_from_weather(df_weather: pd.DataFrame) -> pd.DataFrame:
    """Chuyển đổi bảng thời tiết 48 giờ thành đúng 15 đặc trưng đầu vào cho mô hình RF."""
    dt = pd.to_datetime(df_weather["datetime"])
    hr = dt.dt.hour
    mnth = dt.dt.month
    # Python day_of_week: Mon=0..Sun=6 -> UCI weekday: Sun=0, Mon=1..Sat=6
    wd_uci = (dt.dt.day_of_week + 1) % 7
    workingday = (dt.dt.day_of_week < 5).astype(int)
    season = mnth.map(_month_to_season)

    return pd.DataFrame(
        {
            "yr": 1,  # dùng hệ số tăng trưởng năm mới nhất của mô hình
            "temp_c": df_weather["temp_c"].astype(float).values,
            "hum_pct": df_weather["hum_pct"].astype(float).values,
            "windspeed_kmh": df_weather["windspeed_kmh"].astype(float).values,
            "hr_sin": np.sin(2 * np.pi * hr / 24.0).values,
            "hr_cos": np.cos(2 * np.pi * hr / 24.0).values,
            "mnth_sin": np.sin(2 * np.pi * mnth / 12.0).values,
            "mnth_cos": np.cos(2 * np.pi * mnth / 12.0).values,
            "weekday_sin": np.sin(2 * np.pi * wd_uci / 7.0).values,
            "weekday_cos": np.cos(2 * np.pi * wd_uci / 7.0).values,
            "hr": hr.values,
            "season": season.values,
            "holiday": 0,
            "workingday": workingday.values,
            "weathersit_clean": df_weather["weathersit_clean"].astype(int).values,
        }
    )


def _simulate_local_stations(city_key: str) -> pd.DataFrame:
    """Sinh mạng lưới trạm mẫu chân thực khi chọn Hà Nội / TP.HCM hoặc khi mất mạng."""
    cfg = CITIES[city_key]
    rng = np.random.default_rng(42)

    if "Hà Nội" in city_key:
        landmarks = [
            ("Hồ Hoàn Kiếm – Đinh Tiên Hoàng", 21.0287, 105.8524),
            ("Ga Hà Nội – Lê Duẩn", 21.0245, 105.8412),
            ("Công viên Thống Nhất – Trần Nhân Tông", 21.0168, 105.8465),
            ("ĐH Bách Khoa – Giải Phóng", 21.0055, 105.8431),
            ("Hồ Tây – Trích Sài", 21.0485, 105.8148),
            ("Lăng Bác – Hùng Vương", 21.0369, 105.8347),
            ("Vincom Bà Triệu", 21.0112, 105.8495),
            ("Cầu Giấy – Công viên Thủ Lệ", 21.0306, 105.8058),
            ("Mỹ Đình – Lê Đức Thọ", 21.0282, 105.7689),
            ("Times City – Minh Khai", 20.9951, 105.8682),
            ("Royal City – Nguyễn Trãi", 21.0029, 105.8152),
            ("ĐH Quốc Gia – Xuân Thủy", 21.0378, 105.7825),
            ("Nhà Hát Lớn – Tràng Tiền", 21.0242, 105.8576),
            ("Công viên Nghĩa Đô – Hoàng Quốc Việt", 21.0419, 105.7955),
            ("ĐH Điện Lực – 235 Hoàng Quốc Việt", 21.0464, 105.7852),
            ("Bến xe Giáp Bát", 20.9803, 105.8415),
        ]
    elif "TP. Hồ Chí Minh" in city_key:
        landmarks = [
            ("Phố đi bộ Nguyễn Huệ", 10.7744, 106.7037),
            ("Chợ Bến Thành – Lê Lợi", 10.7725, 106.6980),
            ("Nhà thờ Đức Bà – Công xã Paris", 10.7798, 106.6990),
            ("Công viên 23/9 – Phạm Ngũ Lão", 10.7687, 106.6938),
            ("Bến Bạch Đằng – Tôn Đức Thắng", 10.7736, 106.7069),
            ("Landmark 81 – Vinhomes Central Park", 10.7949, 106.7218),
            ("Hồ Con Rùa – Võ Văn Tần", 10.7827, 106.6959),
            ("Công viên Tao Đàn", 10.7745, 106.6922),
            ("Thảo Cầm Viên – Nguyễn Bỉnh Khiêm", 10.7875, 106.7052),
            ("Cầu Ánh Sao – Phú Mỹ Hưng", 10.7279, 106.7186),
            ("ĐH Bách Khoa TP.HCM – Lý Thường Kiệt", 10.7721, 106.6579),
            ("Sân bay Tân Sơn Nhất – Trường Sơn", 10.8135, 106.6645),
        ]
    else:
        landmarks = [
            ("Union Station – Columbus Circle", 38.8970, -77.0063),
            ("Lincoln Memorial – National Mall", 38.8893, -77.0502),
            ("Dupont Circle Metro", 38.9096, -77.0434),
            ("Capitol Hill – Eastern Market", 38.8842, -76.9958),
            ("Georgetown Waterfront", 38.9022, -77.0628),
            ("Foggy Bottom / GWU", 38.9006, -77.0503),
            ("Chinatown / Gallery Place", 38.8983, -77.0219),
            ("Navy Yard – Ballpark", 38.8765, -77.0051),
            ("Adams Morgan – 18th St", 38.9218, -77.0422),
            ("U Street Corridor", 38.9170, -77.0289),
            ("Smithsonian Metro – Independence Ave", 38.8880, -77.0280),
            ("Pentagon City Metro", 38.8629, -77.0595),
            ("Logan Circle – 14th St", 38.9097, -77.0319),
            ("Columbia Heights Metro", 38.9287, -77.0327),
        ]

    rows = []
    for idx, (name, lat, lon) in enumerate(landmarks, start=1):
        cap = int(rng.integers(15, 32))
        if idx % 4 == 1:
            bikes = int(rng.integers(0, 2))  # cạn xe
        elif idx % 4 == 2:
            bikes = max(cap - int(rng.integers(0, 2)), 1)  # đầy bến
        else:
            bikes = int(rng.integers(4, max(cap - 3, 5)))
        ebikes = min(bikes, int(rng.integers(0, max(bikes // 2 + 1, 1))))
        docks = max(cap - bikes, 0)
        rows.append(
            {
                "station_id": f"SIM_{idx:03d}",
                "name": name,
                "lat": lat,
                "lon": lon,
                "capacity": cap,
                "num_bikes_available": bikes,
                "num_ebikes_available": ebikes,
                "num_docks_available": docks,
            }
        )
    return pd.DataFrame(rows)


def fetch_live_stations(city_key: str) -> Tuple[pd.DataFrame, str, bool]:
    """
    Lấy trạng thái trạm xe đạp thực tế từ GBFS Capital Bikeshare (nếu chọn Washington D.C.).
    Trả về: (df_stations, last_updated_str, is_live).
    """
    cfg = CITIES[city_key]
    if not cfg["has_gbfs"]:
        return (
            _simulate_local_stations(city_key),
            datetime.now().strftime("%Y-%m-%d %H:%M") + " (Mạng lưới trạm mẫu nội địa)",
            False,
        )

    try:
        info_raw = _fetch_json(GBFS_INFO_URL, timeout=8)
        status_raw = _fetch_json(GBFS_STATUS_URL, timeout=8)

        df_info = pd.DataFrame(info_raw["data"]["stations"])[
            ["station_id", "name", "lat", "lon", "capacity"]
        ]
        df_st = pd.DataFrame(status_raw["data"]["stations"])
        for col in ("num_bikes_available", "num_ebikes_available", "num_docks_available", "is_renting"):
            if col not in df_st.columns:
                df_st[col] = 0 if col != "is_renting" else 1

        df_st = df_st[df_st["is_renting"] == 1][
            ["station_id", "num_bikes_available", "num_ebikes_available", "num_docks_available"]
        ]
        merged = df_info.merge(df_st, on="station_id", how="inner")
        merged = merged[merged["capacity"] > 0].reset_index(drop=True)

        ts_unix = status_raw.get("last_updated", 0)
        ts_str = (
            datetime.fromtimestamp(ts_unix).strftime("%Y-%m-%d %H:%M:%S")
            if ts_unix
            else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        return merged, f"{ts_str} (Capital Bikeshare GBFS Live)", True
    except Exception:
        return (
            _simulate_local_stations(city_key),
            datetime.now().strftime("%Y-%m-%d %H:%M") + " (Dự phòng Offline)",
            False,
        )


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(a, 1.0)))


def generate_rebalancing_plan(
    df_stations: pd.DataFrame,
    low_bike_thr: int = 2,
    low_dock_thr: int = 2,
    n_trucks: int = 6,
    truck_capacity: int = 15,
    max_distance_km: float = 5.0,
) -> Tuple[pd.DataFrame, list]:
    """
    Thuật toán ghép cặp điều phối thực tế (Haversine Nearest-Neighbor có giới hạn bán kính):
    - Tìm các trạm CẠN XE (num_bikes_available <= low_bike_thr) cần bơm gấp.
    - Tìm các trạm ĐẦY BẾN / DƯ XE (num_docks_available <= low_dock_thr hoặc >75% sức chứa).
    - Ghép mỗi trạm thiếu với trạm thừa gần nhất trong phạm vi max_distance_km để tối ưu chi phí vận hành.
    Trả về: (plan_df, routes_list để vẽ trực tiếp tuyến xe tải lên bản đồ).
    """
    needy = df_stations[df_stations["num_bikes_available"] <= low_bike_thr].copy()
    needy = needy.sort_values(["num_bikes_available", "capacity"], ascending=[True, False])

    surplus = df_stations[
        (df_stations["num_docks_available"] <= low_dock_thr)
        | (df_stations["num_bikes_available"] >= np.maximum(df_stations["capacity"] * 0.75, 8))
    ].copy()
    surplus["spare_bikes"] = np.maximum(
        surplus["num_bikes_available"] - np.ceil(surplus["capacity"] * 0.5).astype(int), 0
    )
    surplus = surplus[surplus["spare_bikes"] >= 3].copy()

    empty_df = pd.DataFrame(
        columns=[
            "Xe tải",
            "Mức ưu tiên",
            "Trạm lấy xe (Đang dư)",
            "Trạm giao xe (Đang cạn)",
            "Số xe chuyển",
            "Quãng đường (km)",
            "Trạng thái sau điều phối",
        ]
    )
    if needy.empty or surplus.empty:
        return empty_df, []

    plan_rows = []
    routes = []
    used_surplus: Dict[str, int] = dict(zip(surplus["station_id"], surplus["spare_bikes"]))

    for _, dst in needy.iterrows():
        if len(plan_rows) >= n_trucks:
            break
        need_qty = int(max(min(math.ceil(dst["capacity"] * 0.45) - dst["num_bikes_available"], truck_capacity), 4))

        best_src = None
        best_dist = max_distance_km + 1e-6
        for _, src in surplus.iterrows():
            sid = src["station_id"]
            if sid == dst["station_id"] or used_surplus.get(sid, 0) < 3:
                continue
            d_km = _haversine_km(src["lat"], src["lon"], dst["lat"], dst["lon"])
            if d_km <= max_distance_km and d_km < best_dist:
                best_dist = d_km
                best_src = src

        if best_src is None:
            continue

        sid = best_src["station_id"]
        move_qty = int(min(need_qty, used_surplus[sid], truck_capacity))
        used_surplus[sid] -= move_qty

        truck_name = f"Xe tải #{len(plan_rows) + 1:02d}"
        priority = "KHẨN CẤP (0 xe)" if dst["num_bikes_available"] == 0 else "ƯU TIÊN CAO"
        plan_rows.append(
            {
                "Xe tải": truck_name,
                "Mức ưu tiên": priority,
                "Trạm lấy xe (Đang dư)": f"{best_src['name']} ({int(best_src['num_bikes_available'])}/{int(best_src['capacity'])} xe)",
                "Trạm giao xe (Đang cạn)": f"{dst['name']} ({int(dst['num_bikes_available'])}/{int(dst['capacity'])} xe)",
                "Số xe chuyển": f"{move_qty} xe",
                "Quãng đường (km)": round(best_dist, 2),
                "Trạng thái sau điều phối": f"Trạm nhận tăng lên {int(dst['num_bikes_available']) + move_qty} xe",
            }
        )
        routes.append(
            {
                "truck": truck_name,
                "src_name": best_src["name"],
                "src_lat": float(best_src["lat"]),
                "src_lon": float(best_src["lon"]),
                "dst_name": dst["name"],
                "dst_lat": float(dst["lat"]),
                "dst_lon": float(dst["lon"]),
                "move_qty": move_qty,
                "dist_km": round(best_dist, 2),
            }
        )

    return (pd.DataFrame(plan_rows) if plan_rows else empty_df), routes


def enrich_station_metrics(df_stations: pd.DataFrame, low_bike_thr: int = 2, low_dock_thr: int = 2) -> pd.DataFrame:
    """
    Tính các chỉ số vận hành thực tế theo chuẩn GBFS Monitoring:
    - classic_bikes: số xe đạp cơ (không phải e-bike)
    - fill_pct: % lấp đầy bến
    - imbalance_score: điểm mất cân bằng từ -100 (cạn sạch) đến +100 (đầy cứng), 0 = cân bằng lý tưởng (50%)
    - trang_thai: phân loại 4 mức hành động
    """
    out = df_stations.copy()
    out["classic_bikes"] = np.maximum(out["num_bikes_available"] - out["num_ebikes_available"], 0)
    out["fill_pct"] = (out["num_bikes_available"] / np.maximum(out["capacity"], 1) * 100.0).round(1)
    out["imbalance_score"] = ((out["fill_pct"] - 50.0) * 2.0).round(1)

    def _status(row):
        if row["num_bikes_available"] <= low_bike_thr:
            return "Cạn xe (Cần bơm gấp)"
        if row["num_docks_available"] <= low_dock_thr:
            return "Đầy bến (Cần rút xe)"
        if row["num_bikes_available"] <= low_bike_thr + 3:
            return "Sắp cạn (Theo dõi)"
        return "Ổn định"

    out["trang_thai"] = out.apply(_status, axis=1)
    return out


def find_nearest_stations(df_stations: pd.DataFrame, station_name: str, top_n: int = 5) -> pd.DataFrame:
    """Tìm Top N trạm gần nhất xung quanh một trạm đang soi (tính khoảng cách thực tế Haversine)."""
    sel = df_stations[df_stations["name"] == station_name]
    if sel.empty:
        return pd.DataFrame()
    lat0, lon0 = float(sel.iloc[0]["lat"]), float(sel.iloc[0]["lon"])
    others = df_stations[df_stations["name"] != station_name].copy()
    others["dist_km"] = [
        _haversine_km(lat0, lon0, float(la), float(lo))
        for la, lo in zip(others["lat"], others["lon"])
    ]
    near = others.nsmallest(top_n, "dist_km").copy()
    near["Khoảng cách"] = near["dist_km"].map(lambda d: f"{int(d * 1000)} m" if d < 1.0 else f"{d:.2f} km")
    res = near[
        ["name", "Khoảng cách", "num_bikes_available", "num_ebikes_available", "num_docks_available", "trang_thai"]
    ].copy()
    res.columns = ["Trạm lân cận", "Khoảng cách", "Tổng xe", "Xe điện", "Chỗ trống", "Trạng thái"]
    return res


def compute_live_delta(prev_df: pd.DataFrame | None, curr_df: pd.DataFrame) -> pd.DataFrame:
    """So sánh 2 lần quét GBFS liên tiếp để tìm các trạm vừa phát sinh lượt thuê (-) hoặc trả (+)."""
    if prev_df is None or prev_df.empty:
        return pd.DataFrame()
    m = curr_df[["station_id", "name", "num_bikes_available", "num_docks_available", "capacity"]].merge(
        prev_df[["station_id", "num_bikes_available"]],
        on="station_id",
        suffixes=("_now", "_prev"),
    )
    m["delta_bikes"] = m["num_bikes_available_now"] - m["num_bikes_available_prev"]
    changed = m[m["delta_bikes"] != 0].copy()
    if changed.empty:
        return pd.DataFrame()
    changed["abs_delta"] = changed["delta_bikes"].abs()
    changed = changed.sort_values("abs_delta", ascending=False)
    changed["Sự kiện"] = changed["delta_bikes"].map(
        lambda d: f"Vừa trả +{d} xe" if d > 0 else f"Vừa thuê {d} xe"
    )
    out = changed[["name", "Sự kiện", "num_bikes_available_prev", "num_bikes_available_now", "num_docks_available"]].copy()
    out.columns = ["Trạm", "Biến động vừa ghi nhận", "Trước đó", "Hiện tại", "Chỗ trống"]
    return out

