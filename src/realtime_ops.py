"""
Module Ứng dụng Realtime tại Hà Nội cho đề tài PT05 (Xe đạp công cộng).
- Nguồn 1 (Live thật 100%, miễn phí): Open-Meteo Forecast API (nhiệt độ, độ ẩm, gió, mưa 48h tới tại Hà Nội).
- Nguồn 2 (Live thật 100%, miễn phí): Open-Meteo Air Quality API (bụi mịn PM2.5 & chỉ số US AQI 48h tới tại Hà Nội).
- Kết hợp mô hình Random Forest tách Casual + Registered đã huấn luyện từ bộ UCI (học chuyển giao
  có quy đổi quy mô đội xe Hà Nội ~1.000 xe / 79 trạm TNGo + hệ số điều chỉnh chất lượng không khí PM2.5/AQI).
- Tự động dự phòng Offline nếu phòng thi không có Internet.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

HANOI_ZONES: Dict[str, Dict[str, Any]] = {
    "Toàn TP. Hà Nội (Trung tâm)": {
        "lat": 21.0285,
        "lon": 105.8542,
        "focus_commute": "Ga Metro Cát Linh – Hà Đông, Cầu Giấy, Ba Đình, khu văn phòng",
        "focus_leisure": "Hồ Hoàn Kiếm, Hồ Tây, Công viên Thống Nhất",
    },
    "Cầu Giấy – ĐH Điện Lực (Hoàng Quốc Việt)": {
        "lat": 21.0464,
        "lon": 105.7852,
        "focus_commute": "Cụm ĐH Điện Lực – ĐHQGHN – Ga Metro Cầu Giấy – Duy Tân",
        "focus_leisure": "Công viên Nghĩa Đô, Công viên Cầu Giấy, Hồ Tây phía Nam",
    },
    "Hoàn Kiếm – Phố cổ & Hồ Gươm": {
        "lat": 21.0287,
        "lon": 105.8524,
        "focus_commute": "Tràng Tiền, Lý Thường Kiệt, Ga Hà Nội, Trần Hưng Đạo",
        "focus_leisure": "Phố đi bộ Hồ Hoàn Kiếm, Nhà Hát Lớn, Vườn hoa Lý Thái Tổ",
    },
    "Tây Hồ – Trục ven Hồ Tây": {
        "lat": 21.0583,
        "lon": 105.8235,
        "focus_commute": "Lạc Long Quân, Thụy Khuê, Võ Chí Công",
        "focus_leisure": "Đường Thanh Niên, Trích Sài, Quảng An, Phủ Tây Hồ",
    },
    "Đống Đa – Hai Bà Trưng": {
        "lat": 21.0124,
        "lon": 105.8400,
        "focus_commute": "Ga Cát Linh, Thái Hà, ĐH Bách Khoa – Xây Dựng – KTQD",
        "focus_leisure": "Công viên Thống Nhất, Hồ Thiền Quang, Hồ Đắc Di",
    },
}


def _fetch_json(url: str, timeout: int = 8) -> dict:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "BikeSharePT05-HanoiOps/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def map_wmo_to_weathersit(wmo_code: int) -> Tuple[int, str]:
    """Quy đổi mã thời tiết chuẩn WMO sang thang weathersit_clean (1, 2, 3) của mô hình UCI."""
    if wmo_code in (0, 1):
        return 1, "Quang đãng / Ít mây"
    if wmo_code in (2, 3, 45, 48):
        return 2, "Nhiều mây / Sương mù"
    return 3, "Mưa / Mưa rào / Giông"


def classify_aqi(us_aqi: float) -> Tuple[str, str, float]:
    """
    Phân loại mức chất lượng không khí theo chuẩn US AQI và hệ số ảnh hưởng tới nhu cầu đạp xe ngoài trời.
    Trả về: (nhãn tiếng Việt, mã màu hex, hệ số điều chỉnh nhu cầu).
    """
    if us_aqi <= 50:
        return "Tốt", "#10b981", 1.00
    if us_aqi <= 100:
        return "Trung bình", "#3b82f6", 0.96
    if us_aqi <= 150:
        return "Kém (Nhạy cảm)", "#f59e0b", 0.88
    if us_aqi <= 200:
        return "Xấu (Ô nhiễm)", "#ef4444", 0.76
    return "Rất xấu (Nguy hại)", "#991b1b", 0.62


def _month_to_season(month: int) -> int:
    if month in (12, 1, 2):
        return 1
    if month in (3, 4, 5):
        return 2
    if month in (6, 7, 8):
        return 3
    return 4


def fetch_hanoi_realtime_48h(zone_key: str) -> Tuple[pd.DataFrame, Dict[str, Any], bool]:
    """
    Lấy đồng thời Thời tiết thật + Bụi mịn PM2.5 / US AQI thật tại Hà Nội cho 48 giờ tương lai.
    Trả về: (df_48h, current_info, is_live).
    """
    cfg = HANOI_ZONES[zone_key]
    w_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={cfg['lat']}&longitude={cfg['lon']}"
        f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation_probability,weather_code"
        f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
        f"&forecast_days=3&timezone=Asia%2FBangkok"
    )
    aq_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude={cfg['lat']}&longitude={cfg['lon']}"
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

        # Lấy thêm chất lượng không khí PM2.5 / US AQI
        aq_live = False
        cur_pm25 = 45.0
        cur_aqi = 120.0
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
            df_w["pm2_5"] = cur_pm25
            df_w["us_aqi"] = cur_aqi

        df_w["pm2_5"] = df_w["pm2_5"].ffill().bfill().fillna(cur_pm25)
        df_w["us_aqi"] = df_w["us_aqi"].ffill().bfill().fillna(cur_aqi)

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

        aqi_info = df_w["us_aqi"].map(classify_aqi)
        df_w["aqi_label"] = [a[0] for a in aqi_info]
        df_w["aqi_factor"] = [a[2] for a in aqi_info]

        cur_wmo = int(cur.get("weather_code", df_w["wmo_code"].iloc[0]))
        cur_ws, cur_wlbl = map_wmo_to_weathersit(cur_wmo)
        cur_aqi_lbl, cur_aqi_col, cur_aqi_fac = classify_aqi(cur_aqi)

        current_info = {
            "zone": zone_key,
            "time": cur_time_str or df_w["datetime"].iloc[0].strftime("%Y-%m-%d %H:%M"),
            "temp_c": float(cur.get("temperature_2m", df_w["temp_c"].iloc[0])),
            "hum_pct": float(cur.get("relative_humidity_2m", df_w["hum_pct"].iloc[0])),
            "windspeed_kmh": float(cur.get("wind_speed_10m", df_w["windspeed_kmh"].iloc[0])),
            "weathersit_clean": cur_ws,
            "weather_label": cur_wlbl,
            "pm2_5": round(cur_pm25, 1),
            "us_aqi": int(round(cur_aqi)),
            "aqi_label": cur_aqi_lbl,
            "aqi_color": cur_aqi_col,
            "aqi_factor": cur_aqi_fac,
            "aq_live": aq_live,
            "source": "Open-Meteo Weather + Air Quality Live API",
        }
        return df_w, current_info, True

    except Exception:
        # Chế độ dự phòng ngoại tuyến (giữ app chạy mượt nếu phòng thi không có mạng)
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        times = [now + timedelta(hours=i) for i in range(48)]
        hrs = np.array([t.hour for t in times])
        temps = 22.5 + 4.0 * np.sin(2 * np.pi * (hrs - 9) / 24.0)
        hums = np.clip(74.0 - 12.0 * np.sin(2 * np.pi * (hrs - 9) / 24.0), 45, 92)
        winds = np.full(48, 10.0)
        rain_p = np.where((hrs >= 15) & (hrs <= 18), 35.0, 10.0)
        wmo = np.where((hrs >= 15) & (hrs <= 18), 2, 1)
        pm25 = np.round(62.0 + 18.0 * np.cos(2 * np.pi * (hrs - 7) / 24.0), 1)
        aqi = np.round(135.0 + 25.0 * np.cos(2 * np.pi * (hrs - 7) / 24.0), 0)

        df_w = pd.DataFrame(
            {
                "datetime": pd.to_datetime(times),
                "temp_c": np.round(temps, 1),
                "hum_pct": np.round(hums, 0),
                "windspeed_kmh": winds,
                "rain_prob": rain_p,
                "wmo_code": wmo,
                "pm2_5": pm25,
                "us_aqi": aqi,
            }
        )
        mapped = df_w["wmo_code"].map(map_wmo_to_weathersit)
        df_w["weathersit_clean"] = [m[0] for m in mapped]
        df_w["weather_label"] = [m[1] for m in mapped]
        aqi_info = df_w["us_aqi"].map(classify_aqi)
        df_w["aqi_label"] = [a[0] for a in aqi_info]
        df_w["aqi_factor"] = [a[2] for a in aqi_info]

        cur_aqi_lbl, cur_aqi_col, cur_aqi_fac = classify_aqi(float(df_w["us_aqi"].iloc[0]))
        current_info = {
            "zone": zone_key,
            "time": now.strftime("%Y-%m-%d %H:%M"),
            "temp_c": float(df_w["temp_c"].iloc[0]),
            "hum_pct": float(df_w["hum_pct"].iloc[0]),
            "windspeed_kmh": float(df_w["windspeed_kmh"].iloc[0]),
            "weathersit_clean": int(df_w["weathersit_clean"].iloc[0]),
            "weather_label": str(df_w["weather_label"].iloc[0]),
            "pm2_5": float(df_w["pm2_5"].iloc[0]),
            "us_aqi": int(df_w["us_aqi"].iloc[0]),
            "aqi_label": cur_aqi_lbl,
            "aqi_color": cur_aqi_col,
            "aqi_factor": cur_aqi_fac,
            "aq_live": False,
            "source": "Dữ liệu dự phòng Offline (Không có kết nối Internet)",
        }
        return df_w, current_info, False


def build_model_features_from_weather(df_weather: pd.DataFrame) -> pd.DataFrame:
    """Chuyển đổi bảng thời tiết 48 giờ Hà Nội thành đúng 15 đặc trưng đầu vào cho mô hình RF."""
    dt = pd.to_datetime(df_weather["datetime"])
    hr = dt.dt.hour
    mnth = dt.dt.month
    wd_uci = (dt.dt.day_of_week + 1) % 7
    workingday = (dt.dt.day_of_week < 5).astype(int)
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
            "holiday": 0,
            "workingday": workingday.values,
            "weathersit_clean": df_weather["weathersit_clean"].astype(int).values,
        }
    )
