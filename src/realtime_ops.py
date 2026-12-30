"""
Lấy dữ liệu thời tiết và chất lượng không khí 48 giờ tới cho Hà Nội (Open-Meteo)
và chuẩn bị đặc trưng đầu vào cho mô hình dự báo nhu cầu xe đạp công cộng.
"""

from __future__ import annotations

import json
import math
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

# Tọa độ trung tâm Hà Nội
HANOI_LAT = 21.0285
HANOI_LON = 105.8542

# Quy mô đội xe Capital Bikeshare năm 2012 (~1.900 xe theo MobilityLab / Wikipedia)
CAPITAL_BIKESHARE_2012_FLEET = 1900.0

# Quy mô đội xe TNGo Hà Nội công bố khi khai trương năm 2023 (1.000 xe, 79 trạm)
TNGO_HANOI_2023_FLEET = 1000

# Ngày lễ dương lịch cố định tại Việt Nam (tháng, ngày)
VN_FIXED_HOLIDAYS = {
    (1, 1),   # Tết Dương lịch
    (4, 30),  # Ngày Giải phóng miền Nam
    (5, 1),   # Quốc tế Lao động
    (9, 2),   # Quốc khánh
}


def _fetch_json(url: str, timeout: int = 8) -> dict:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "BikeSharePT05-HanoiForecast/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def map_wmo_to_weathersit(wmo_code: int) -> Tuple[int, str]:
    """Quy đổi mã thời tiết WMO sang thang weathersit_clean (1, 2, 3) của bộ UCI."""
    if wmo_code in (0, 1):
        return 1, "Quang đãng"
    if wmo_code in (2, 3, 45, 48):
        return 2, "Nhiều mây"
    return 3, "Có mưa"


def classify_aqi(us_aqi: float | None) -> Tuple[str, str, float]:
    """
    Phân loại US AQI và hệ số giảm cầu giả định do nhóm tự chọn (chưa có nguồn thực nghiệm).
    Trả về: (nhãn, mã màu, hệ số nhân).
    """
    if us_aqi is None or (isinstance(us_aqi, float) and np.isnan(us_aqi)):
        return "Không có dữ liệu", "#64748b", 1.00
    if us_aqi <= 50:
        return "Tốt", "#10b981", 1.00
    if us_aqi <= 100:
        return "Trung bình", "#3b82f6", 0.96
    if us_aqi <= 150:
        return "Kém", "#d97706", 0.88
    if us_aqi <= 200:
        return "Xấu", "#dc2626", 0.76
    return "Rất xấu", "#991b1b", 0.62


def _month_to_season(month: int) -> int:
    if month in (12, 1, 2):
        return 1
    if month in (3, 4, 5):
        return 2
    if month in (6, 7, 8):
        return 3
    return 4


def fetch_hanoi_forecast_48h() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Tải dự báo thời tiết và chất lượng không khí 48 giờ tới cho Hà Nội từ Open-Meteo.
    Tách rõ trạng thái weather_live và aqi_live; không điền số giả khi API không khí lỗi.
    """
    w_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={HANOI_LAT}&longitude={HANOI_LON}"
        f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation_probability,weather_code"
        f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
        f"&forecast_days=3&timezone=Asia%2FBangkok"
    )
    aq_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude={HANOI_LAT}&longitude={HANOI_LON}"
        f"&hourly=pm2_5,us_aqi&current=pm2_5,us_aqi"
        f"&forecast_days=3&timezone=Asia%2FBangkok"
    )

    try:
        w_raw = _fetch_json(w_url, timeout=8)
        hr_w = w_raw["hourly"]
        df_w = pd.DataFrame(
            {
                "datetime": pd.to_datetime(hr_w["time"]),
                "temp_c": pd.to_numeric(pd.Series(hr_w["temperature_2m"]), errors="coerce"),
                "hum_pct": pd.to_numeric(pd.Series(hr_w["relative_humidity_2m"]), errors="coerce"),
                "windspeed_kmh": pd.to_numeric(pd.Series(hr_w["wind_speed_10m"]), errors="coerce"),
                "rain_prob": pd.to_numeric(pd.Series(hr_w["precipitation_probability"]), errors="coerce").fillna(0),
                "wmo_code": pd.to_numeric(pd.Series(hr_w["weather_code"]), errors="coerce").fillna(1).astype(int),
            }
        )

        # Lấy dữ liệu không khí tách biệt; nếu lỗi thì để NaN thay vì bịa số
        aq_live = False
        cur_pm25: float | None = None
        cur_aqi: float | None = None
        try:
            aq_raw = _fetch_json(aq_url, timeout=8)
            hr_aq = aq_raw["hourly"]
            df_aq = pd.DataFrame(
                {
                    "datetime": pd.to_datetime(hr_aq["time"]),
                    "pm2_5": pd.to_numeric(pd.Series(hr_aq["pm2_5"]), errors="coerce"),
                    "us_aqi": pd.to_numeric(pd.Series(hr_aq["us_aqi"]), errors="coerce"),
                }
            )
            df_w = df_w.merge(df_aq, on="datetime", how="left")
            cur_aq = aq_raw.get("current", {})
            if cur_aq.get("pm2_5") is not None:
                cur_pm25 = float(cur_aq["pm2_5"])
            if cur_aq.get("us_aqi") is not None:
                cur_aqi = float(cur_aq["us_aqi"])
            aq_live = True
        except Exception:
            df_w["pm2_5"] = np.nan
            df_w["us_aqi"] = np.nan

        cur = w_raw.get("current", {})
        cur_time_str = cur.get("time")
        if cur_time_str:
            cur_floor = pd.to_datetime(cur_time_str).floor("h")
            df_w = df_w[df_w["datetime"] >= cur_floor].head(48).reset_index(drop=True)
        else:
            df_w = df_w.head(48).reset_index(drop=True)

        mapped = df_w["wmo_code"].map(map_wmo_to_weathersit)
        df_w["weathersit_clean"] = [m[0] for m in mapped]
        df_w["weather_label"] = [m[1] for m in mapped]

        aqi_info = [classify_aqi(v) for v in df_w["us_aqi"]]
        df_w["aqi_label"] = [a[0] for a in aqi_info]
        df_w["aqi_factor"] = [a[2] for a in aqi_info]

        cur_wmo = int(cur.get("weather_code", df_w["wmo_code"].iloc[0]))
        cur_ws, cur_wlbl = map_wmo_to_weathersit(cur_wmo)
        cur_aqi_lbl, cur_aqi_col, cur_aqi_fac = classify_aqi(cur_aqi)
        cur_dt = pd.to_datetime(cur_time_str) if cur_time_str else df_w["datetime"].iloc[0]

        current_info = {
            "time_display": cur_dt.strftime("%H:%M ngày %d/%m/%Y"),
            "temp_c": float(cur.get("temperature_2m", df_w["temp_c"].iloc[0])),
            "hum_pct": float(cur.get("relative_humidity_2m", df_w["hum_pct"].iloc[0])),
            "windspeed_kmh": float(cur.get("wind_speed_10m", df_w["windspeed_kmh"].iloc[0])),
            "weathersit_clean": cur_ws,
            "weather_label": cur_wlbl,
            "pm2_5": round(cur_pm25, 1) if cur_pm25 is not None else None,
            "us_aqi": int(round(cur_aqi)) if cur_aqi is not None else None,
            "aqi_label": cur_aqi_lbl,
            "aqi_color": cur_aqi_col,
            "aqi_factor": cur_aqi_fac,
            "weather_live": True,
            "aq_live": aq_live,
        }
        return df_w, current_info

    except Exception:
        # Chế độ dự phòng ngoại tuyến (thêm nhiễu nhẹ cố định seed để không quá mượt)
        rng = np.random.default_rng(42)
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        times = [now + timedelta(hours=i) for i in range(48)]
        hrs = np.array([t.hour for t in times])

        temps = np.round(21.5 + 3.8 * np.sin(2 * np.pi * (hrs - 9) / 24.0) + rng.normal(0, 0.7, 48), 1)
        hums = np.round(np.clip(74.0 - 11.0 * np.sin(2 * np.pi * (hrs - 9) / 24.0) + rng.normal(0, 3.0, 48), 45, 95), 0)
        winds = np.round(np.clip(9.5 + rng.normal(0, 2.2, 48), 3.0, 20.0), 1)
        rain_p = np.round(np.clip(np.where((hrs >= 15) & (hrs <= 18), 40.0, 12.0) + rng.normal(0, 8.0, 48), 0, 85), 0)
        wmo = np.where(rain_p >= 55, 61, np.where(rain_p >= 30, 2, 1))

        df_w = pd.DataFrame(
            {
                "datetime": pd.to_datetime(times),
                "temp_c": temps,
                "hum_pct": hums,
                "windspeed_kmh": winds,
                "rain_prob": rain_p,
                "wmo_code": wmo,
                "pm2_5": np.nan,
                "us_aqi": np.nan,
            }
        )
        mapped = df_w["wmo_code"].map(map_wmo_to_weathersit)
        df_w["weathersit_clean"] = [m[0] for m in mapped]
        df_w["weather_label"] = [m[1] for m in mapped]
        df_w["aqi_label"] = "Không có dữ liệu"
        df_w["aqi_factor"] = 1.0

        current_info = {
            "time_display": now.strftime("%H:%M ngày %d/%m/%Y"),
            "temp_c": float(df_w["temp_c"].iloc[0]),
            "hum_pct": float(df_w["hum_pct"].iloc[0]),
            "windspeed_kmh": float(df_w["windspeed_kmh"].iloc[0]),
            "weathersit_clean": int(df_w["weathersit_clean"].iloc[0]),
            "weather_label": str(df_w["weather_label"].iloc[0]),
            "pm2_5": None,
            "us_aqi": None,
            "aqi_label": "Không có dữ liệu",
            "aqi_color": "#64748b",
            "aqi_factor": 1.0,
            "weather_live": False,
            "aq_live": False,
        }
        return df_w, current_info


def build_model_features_from_weather(df_weather: pd.DataFrame) -> pd.DataFrame:
    """Chuyển đổi thời tiết 48 giờ thành 15 đặc trưng đầu vào cho mô hình RF (có xét ngày lễ VN)."""
    dt = pd.to_datetime(df_weather["datetime"])
    hr = dt.dt.hour
    mnth = dt.dt.month
    wd_uci = (dt.dt.day_of_week + 1) % 7

    is_holiday = np.array(
        [1 if (m, d) in VN_FIXED_HOLIDAYS else 0 for m, d in zip(dt.dt.month, dt.dt.day)],
        dtype=int,
    )
    workingday = np.where((dt.dt.day_of_week < 5) & (is_holiday == 0), 1, 0)
    season = mnth.map(_month_to_season)

    return pd.DataFrame(
        {
            "yr": 1,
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
            "holiday": is_holiday,
            "workingday": workingday,
            "weathersit_clean": df_weather["weathersit_clean"].astype(int).values,
        }
    )


# 15 điểm trạm tiêu biểu tại Hà Nội (tọa độ GPS thực tế) dùng để mô phỏng phân bổ nhu cầu dự báo
# Lưu ý: trọng số đi làm (w_reg) và vãng lai (w_cas) là tham số phân bổ theo đặc thù khu vực,
# không phải dữ liệu cảm biến trực tiếp từ TNGo.
HANOI_STATIONS = [
    {"id": "HN01", "name": "ĐH Điện Lực – 235 Hoàng Quốc Việt", "district": "Cầu Giấy", "zone": "Đi làm / Sinh viên", "lat": 21.0464, "lon": 105.7852, "base_bikes": 18, "w_reg": 0.085, "w_cas": 0.025},
    {"id": "HN02", "name": "Ga Metro Cầu Giấy", "district": "Cầu Giấy", "zone": "Đi làm / Giao thông", "lat": 21.0306, "lon": 105.8030, "base_bikes": 24, "w_reg": 0.105, "w_cas": 0.040},
    {"id": "HN03", "name": "Ga Metro Cát Linh", "district": "Đống Đa", "zone": "Đi làm / Giao thông", "lat": 21.0285, "lon": 105.8266, "base_bikes": 26, "w_reg": 0.110, "w_cas": 0.045},
    {"id": "HN04", "name": "ĐHQGHN – Xuân Thủy", "district": "Cầu Giấy", "zone": "Đi làm / Sinh viên", "lat": 21.0378, "lon": 105.7825, "base_bikes": 20, "w_reg": 0.085, "w_cas": 0.030},
    {"id": "HN05", "name": "Ga Hà Nội – Lê Duẩn", "district": "Hoàn Kiếm", "zone": "Đi làm / Giao thông", "lat": 21.0245, "lon": 105.8412, "base_bikes": 22, "w_reg": 0.090, "w_cas": 0.055},
    {"id": "HN06", "name": "ĐH Bách Khoa – Giải Phóng", "district": "Hai Bà Trưng", "zone": "Đi làm / Sinh viên", "lat": 21.0055, "lon": 105.8431, "base_bikes": 20, "w_reg": 0.085, "w_cas": 0.030},
    {"id": "HN07", "name": "Vincom Bà Triệu", "district": "Hai Bà Trưng", "zone": "Hỗn hợp", "lat": 21.0112, "lon": 105.8495, "base_bikes": 18, "w_reg": 0.070, "w_cas": 0.065},
    {"id": "HN08", "name": "Royal City – Nguyễn Trãi", "district": "Thanh Xuân", "zone": "Hỗn hợp", "lat": 21.0029, "lon": 105.8152, "base_bikes": 18, "w_reg": 0.070, "w_cas": 0.055},
    {"id": "HN09", "name": "Hồ Hoàn Kiếm – Đinh Tiên Hoàng", "district": "Hoàn Kiếm", "zone": "Vãng lai / Du lịch", "lat": 21.0287, "lon": 105.8524, "base_bikes": 24, "w_reg": 0.045, "w_cas": 0.160},
    {"id": "HN10", "name": "Nhà Hát Lớn – Tràng Tiền", "district": "Hoàn Kiếm", "zone": "Vãng lai / Du lịch", "lat": 21.0242, "lon": 105.8576, "base_bikes": 18, "w_reg": 0.045, "w_cas": 0.110},
    {"id": "HN11", "name": "Hồ Tây – Trích Sài", "district": "Tây Hồ", "zone": "Vãng lai / Du lịch", "lat": 21.0485, "lon": 105.8148, "base_bikes": 20, "w_reg": 0.035, "w_cas": 0.135},
    {"id": "HN12", "name": "Đường Thanh Niên – Trúc Bạch", "district": "Tây Hồ", "zone": "Vãng lai / Du lịch", "lat": 21.0468, "lon": 105.8374, "base_bikes": 18, "w_reg": 0.035, "w_cas": 0.105},
    {"id": "HN13", "name": "Lăng Bác – Hùng Vương", "district": "Ba Đình", "zone": "Vãng lai / Du lịch", "lat": 21.0369, "lon": 105.8347, "base_bikes": 16, "w_reg": 0.045, "w_cas": 0.060},
    {"id": "HN14", "name": "Công viên Thống Nhất – Trần Nhân Tông", "district": "Hai Bà Trưng", "zone": "Hỗn hợp", "lat": 21.0168, "lon": 105.8465, "base_bikes": 16, "w_reg": 0.050, "w_cas": 0.050},
    {"id": "HN15", "name": "Công viên Nghĩa Đô – Hoàng Quốc Việt", "district": "Cầu Giấy", "zone": "Hỗn hợp", "lat": 21.0419, "lon": 105.7955, "base_bikes": 16, "w_reg": 0.045, "w_cas": 0.035},
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(a, 1.0)))


def allocate_hanoi_stations_for_hour(
    pred_reg: float,
    pred_cas: float,
    eff_hourly_cap: int,
    station_added_map: Dict[str, int] | None = None,
) -> pd.DataFrame:
    """
    Phân bổ nhu cầu dự báo của 1 khung giờ (pred_reg, pred_cas) và công suất khả dụng
    về 15 trạm tiêu biểu tại Hà Nội để phục vụ thao tác điều phối trực quan trên bản đồ.
    """
    added = station_added_map or {}
    df_s = pd.DataFrame(HANOI_STATIONS)
    base_sum = float(df_s["base_bikes"].sum())
    df_s["xe_hien_co"] = np.maximum(
        np.round(df_s["base_bikes"] / base_sum * eff_hourly_cap).astype(int), 4
    )
    df_s["xe_bo_sung"] = df_s["name"].map(lambda n: int(added.get(n, 0)))
    df_s["tong_cung"] = df_s["xe_hien_co"] + df_s["xe_bo_sung"]

    df_s["cau_di_lam"] = np.round(pred_reg * df_s["w_reg"]).astype(int)
    df_s["cau_vang_lai"] = np.round(pred_cas * df_s["w_cas"]).astype(int)
    df_s["cau_du_bao"] = df_s["cau_di_lam"] + df_s["cau_vang_lai"]
    df_s["chenh_lech"] = df_s["tong_cung"] - df_s["cau_du_bao"]  # < 0 là thiếu xe, > 0 là dư xe
    df_s["thieu_xe"] = np.maximum(-df_s["chenh_lech"], 0)
    df_s["du_xe"] = np.maximum(df_s["chenh_lech"], 0)

    def _st_state(row):
        if row["thieu_xe"] >= 5:
            return "Thiếu nhiều xe"
        if row["thieu_xe"] > 0:
            return "Thiếu nhẹ"
        if row["du_xe"] >= 8:
            return "Đang dư xe (Nguồn rút)"
        return "Cân bằng"

    df_s["trang_thai"] = df_s.apply(_st_state, axis=1)
    df_s["marker_size"] = np.clip(df_s["cau_du_bao"], 8, 45)
    return df_s


def build_hanoi_map_routes(df_st: pd.DataFrame, max_routes: int = 5, max_km: float = 6.0) -> Tuple[pd.DataFrame, list]:
    """
    Ghép các trạm đang thiếu xe với trạm đang dư xe gần nhất trong phạm vi max_km.
    Trả về (bảng tuyến đề xuất, danh sách tọa độ vẽ lên bản đồ).
    """
    needy = df_st[df_st["thieu_xe"] > 0].sort_values("thieu_xe", ascending=False)
    surplus = df_st[df_st["du_xe"] >= 3].copy()
    if needy.empty or surplus.empty:
        return pd.DataFrame(columns=["Tuyến", "Trạm lấy xe", "Trạm nhận xe", "Số xe chuyển", "Khoảng cách (km)"]), []

    rem_surplus = dict(zip(surplus["id"], surplus["du_xe"]))
    rows = []
    routes = []

    for _, dst in needy.iterrows():
        if len(rows) >= max_routes:
            break
        best_src = None
        best_d = max_km + 1e-6
        for _, src in surplus.iterrows():
            sid = src["id"]
            if sid == dst["id"] or rem_surplus.get(sid, 0) < 3:
                continue
            d_km = haversine_km(src["lat"], src["lon"], dst["lat"], dst["lon"])
            if d_km <= max_km and d_km < best_d:
                best_d = d_km
                best_src = src
        if best_src is None:
            continue
        sid = best_src["id"]
        qty = int(min(dst["thieu_xe"], rem_surplus[sid]))
        rem_surplus[sid] -= qty
        route_id = f"Tuyến #{len(rows) + 1}"
        rows.append(
            {
                "Tuyến": route_id,
                "Trạm lấy xe": best_src["name"],
                "Trạm nhận xe": dst["name"],
                "Số xe chuyển": qty,
                "Khoảng cách (km)": round(best_d, 2),
            }
        )
        routes.append(
            {
                "route_id": route_id,
                "src_name": best_src["name"],
                "src_lat": float(best_src["lat"]),
                "src_lon": float(best_src["lon"]),
                "dst_name": dst["name"],
                "dst_lat": float(dst["lat"]),
                "dst_lon": float(dst["lon"]),
                "qty": qty,
                "dist_km": round(best_d, 2),
            }
        )

    return pd.DataFrame(rows), routes


def find_nearest_surplus_stations(df_st: pd.DataFrame, target_name: str, top_n: int = 3) -> pd.DataFrame:
    """Tìm Top N trạm lân cận đang còn dư xe gần nhất với trạm đang chọn."""
    sel = df_st[df_st["name"] == target_name]
    if sel.empty:
        return pd.DataFrame()
    lat0, lon0 = float(sel.iloc[0]["lat"]), float(sel.iloc[0]["lon"])
    cand = df_st[(df_st["name"] != target_name) & (df_st["du_xe"] > 0)].copy()
    if cand.empty:
        return pd.DataFrame()
    cand["dist_km"] = [haversine_km(lat0, lon0, float(la), float(lo)) for la, lo in zip(cand["lat"], cand["lon"])]
    near = cand.nsmallest(top_n, "dist_km").copy()
    near["Khoảng cách"] = near["dist_km"].map(lambda d: f"{int(d * 1000)} m" if d < 1.0 else f"{d:.2f} km")
    out = near[["name", "district", "Khoảng cách", "du_xe", "tong_cung"]].copy()
    out.columns = ["Trạm còn dư xe", "Quận", "Khoảng cách", "Số xe dư", "Tổng xe hiện có"]
    return out

