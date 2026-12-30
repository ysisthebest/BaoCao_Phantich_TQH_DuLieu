"""
Lấy dữ liệu thời tiết và chất lượng không khí 48 giờ tới cho Hà Nội (Open-Meteo)
và chuẩn bị đặc trưng đầu vào cho mô hình dự báo nhu cầu xe đạp công cộng.
"""

from __future__ import annotations

import json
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
