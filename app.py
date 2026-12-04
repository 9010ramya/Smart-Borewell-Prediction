
from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import requests
import math
import json
import os

# ============================================================
# 1. CREATE FLASK APPLICATION
# ============================================================

app = Flask(__name__)

BASE_DIR = app.root_path

MODEL_PATH = os.path.join(BASE_DIR, "models", "borewell_rf_model.joblib")
GROUNDWATER_DATA_PATH = os.path.join(
    BASE_DIR, "data", "andhra_pradesh_groundwater_2021_2023.csv"
)
GEOJSON_PATH = os.path.join(
    BASE_DIR, "static", "geojson", "andhra_pradesh_districts.geojson"
)

# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

try:
    model = joblib.load(MODEL_PATH)
    print("Borewell Random Forest model loaded successfully!")
except Exception:
    app.logger.exception("Model loading failed")
    raise

# ============================================================
# 3. LOAD GROUNDWATER DATA
# ============================================================

GROUNDWATER_LEVEL_COLUMN = "Groundwater Level Quarterly Manual (meter)"

try:
    groundwater_df = pd.read_csv(GROUNDWATER_DATA_PATH)

    groundwater_df["observation_date"] = pd.to_datetime(
        groundwater_df["Data Acquisition Time"],
        dayfirst=True,
        errors="coerce"
    )

    groundwater_df["Latitude"] = pd.to_numeric(
        groundwater_df["Latitude"], errors="coerce"
    )

    groundwater_df["Longitude"] = pd.to_numeric(
        groundwater_df["Longitude"], errors="coerce"
    )

    groundwater_df[GROUNDWATER_LEVEL_COLUMN] = pd.to_numeric(
        groundwater_df[GROUNDWATER_LEVEL_COLUMN],
        errors="coerce"
    )

    groundwater_df = groundwater_df.dropna(
        subset=[
            "observation_date",
            "Latitude",
            "Longitude",
            GROUNDWATER_LEVEL_COLUMN
        ]
    ).copy()

    print(
        f"Loaded {len(groundwater_df):,} official groundwater observations."
    )

except Exception:
    app.logger.exception("Groundwater dataset loading failed")
    groundwater_df = pd.DataFrame()

# ============================================================
# 4. DISTANCE CALCULATION
# ============================================================

def haversine_km(lat1, lon1, lat2, lon2):

    earth_radius_km = 6371.0

    lat1, lon1, lat2, lon2 = map(
        math.radians,
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return 2 * earth_radius_km * math.asin(math.sqrt(a))

# ============================================================
# 5. ELEVATION AND SLOPE
# ============================================================

def get_terrain_data(latitude, longitude):

    latitude_offset = 90.0 / 111320.0

    longitude_scale = max(
        abs(math.cos(math.radians(latitude))),
        0.01
    )

    longitude_offset = 90.0 / (111320.0 * longitude_scale)

    latitudes = [
        latitude,
        latitude + latitude_offset,
        latitude - latitude_offset,
        latitude,
        latitude
    ]

    longitudes = [
        longitude,
        longitude,
        longitude,
        longitude + longitude_offset,
        longitude - longitude_offset
    ]

    response = requests.get(
        "https://api.open-meteo.com/v1/elevation",
        params={
            "latitude": ",".join(
                f"{value:.7f}" for value in latitudes
            ),
            "longitude": ",".join(
                f"{value:.7f}" for value in longitudes
            )
        },
        timeout=15
    )

    response.raise_for_status()

    data = response.json()
    elevations = data.get("elevation", [])

    if (
        len(elevations) != 5
        or any(value is None for value in elevations)
    ):
        raise ValueError("Elevation data is incomplete.")

    center, north, south, east, west = map(float, elevations)

    dz_dx = (east - west) / 180.0
    dz_dy = (north - south) / 180.0

    slope_degrees = math.degrees(
        math.atan(math.sqrt(dz_dx ** 2 + dz_dy ** 2))
    )

    return {
        "elevation": round(center, 2),
        "slope": round(slope_degrees, 2)
    }

# ============================================================
# 6. CHECK ANDHRA PRADESH LOCATION
# ============================================================

def is_inside_ap(latitude, longitude):

    if not os.path.exists(GEOJSON_PATH):
        raise FileNotFoundError(
            f"Andhra Pradesh GeoJSON file not found: {GEOJSON_PATH}"
        )

    with open(GEOJSON_PATH, "r", encoding="utf-8") as file:
        geojson = json.load(file)

    def point_in_ring(point, ring):

        x, y = point
        inside = False

        for i in range(len(ring)):

            x1, y1 = ring[i]
            x2, y2 = ring[(i + 1) % len(ring)]

            if (y1 > y) != (y2 > y):

                intersection = (
                    (x2 - x1) * (y - y1) / (y2 - y1) + x1
                )

                if x < intersection:
                    inside = not inside

        return inside

    for feature in geojson.get("features", []):

        geometry = feature.get("geometry", {})

        if geometry.get("type") == "Polygon":
            polygons = [geometry.get("coordinates", [])]

        elif geometry.get("type") == "MultiPolygon":
            polygons = geometry.get("coordinates", [])

        else:
            continue

        for polygon in polygons:

            if not polygon:
                continue

            outer_ring = polygon[0]

            if point_in_ring(
                (longitude, latitude),
                outer_ring
            ):

                inside_hole = any(
                    point_in_ring(
                        (longitude, latitude),
                        hole
                    )
                    for hole in polygon[1:]
                )

                if not inside_hole:
                    return True

    return False

# ============================================================
# 7. HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template("index.html")

# ============================================================
# 8. AUTOMATIC LOCATION DATA API
# ============================================================

@app.route("/location-data", methods=["GET"])
def location_data():

    try:

        latitude = float(request.args.get("latitude"))
        longitude = float(request.args.get("longitude"))

        if not -90 <= latitude <= 90:
            return jsonify({
                "success": False,
                "error": "Invalid latitude."
            }), 400

        if not -180 <= longitude <= 180:
            return jsonify({
                "success": False,
                "error": "Invalid longitude."
            }), 400

        terrain = get_terrain_data(latitude, longitude)

        return jsonify({
            "success": True,
            "latitude": latitude,
            "longitude": longitude,
            "elevation": terrain["elevation"],
            "slope": terrain["slope"],
            "slope_method": (
                "Estimated from surrounding 90 m DEM elevation samples"
            )
        })

    except requests.RequestException:
        app.logger.exception("Elevation API request failed")

        return jsonify({
            "success": False,
            "error": "Unable to retrieve terrain data."
        }), 503

    except (TypeError, ValueError) as exc:

        return jsonify({
            "success": False,
            "error": str(exc)
        }), 400

    except Exception:
        app.logger.exception("Location data error")

        return jsonify({
            "success": False,
            "error": "Unable to retrieve location data."
        }), 500

# ============================================================
# 9. NEAREST GROUNDWATER STATION
# ============================================================

@app.route("/groundwater-data", methods=["GET"])
def groundwater_data():

    try:

        latitude = float(request.args.get("latitude"))
        longitude = float(request.args.get("longitude"))

        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            return jsonify({
                "success": False,
                "error": "Invalid coordinates."
            }), 400

        if groundwater_df.empty:
            return jsonify({
                "success": False,
                "error": "Groundwater dataset unavailable."
            }), 503

        stations = groundwater_df.groupby(
            ["Station", "District", "Latitude", "Longitude"],
            dropna=False
        ).size().reset_index(name="observation_count")

        stations["distance_km"] = stations.apply(
            lambda row: haversine_km(
                latitude,
                longitude,
                row["Latitude"],
                row["Longitude"]
            ),
            axis=1
        )

        nearest = stations.loc[stations["distance_km"].idxmin()]

        station_rows = groundwater_df[
            (groundwater_df["Station"] == nearest["Station"])
            & (groundwater_df["District"] == nearest["District"])
            & (groundwater_df["Latitude"] == nearest["Latitude"])
            & (groundwater_df["Longitude"] == nearest["Longitude"])
        ].copy()

        station_rows["year"] = (
            station_rows["observation_date"].dt.year
        )

        annual = station_rows.groupby("year")[
            GROUNDWATER_LEVEL_COLUMN
        ].median().reset_index()

        annual_records = [
            {
                "year": int(row["year"]),
                "median_depth_m": round(
                    float(row[GROUNDWATER_LEVEL_COLUMN]), 2
                )
            }
            for _, row in annual.iterrows()
        ]

        latest = station_rows.sort_values(
            "observation_date"
        ).iloc[-1]

        if len(annual) < 2:

            trend = "Insufficient historical data"
            change = None

        else:

            first_median = float(
                annual.iloc[0][GROUNDWATER_LEVEL_COLUMN]
            )

            last_median = float(
                annual.iloc[-1][GROUNDWATER_LEVEL_COLUMN]
            )

            change = round(last_median - first_median, 2)

            if change > 0.5:
                trend = "Falling water table (depth increasing)"

            elif change < -0.5:
                trend = "Rising water table (depth decreasing)"

            else:
                trend = "Relatively stable"

        return jsonify({
            "success": True,
            "station": str(nearest["Station"]),
            "district": str(nearest["District"]),
            "station_latitude": round(
                float(nearest["Latitude"]), 6
            ),
            "station_longitude": round(
                float(nearest["Longitude"]), 6
            ),
            "distance_km": round(
                float(nearest["distance_km"]), 2
            ),
            "observation_count": int(len(station_rows)),
            "latest_observation_date": (
                latest["observation_date"].strftime("%d %b %Y")
            ),
            "latest_groundwater_depth_m": round(
                float(latest[GROUNDWATER_LEVEL_COLUMN]), 2
            ),
            "annual_medians": annual_records,
            "trend": trend,
            "change_m": change,
            "data_note": (
                "Historical measurement at the nearest monitoring "
                "station; not a direct measurement at the selected point."
            )
        })

    except (TypeError, ValueError):
        return jsonify({
            "success": False,
            "error": "Please provide valid coordinates."
        }), 400

    except Exception:
        app.logger.exception("Groundwater lookup error")

        return jsonify({
            "success": False,
            "error": "Unable to retrieve groundwater history."
        }), 500

# ============================================================
# 10. GROUNDWATER STATIONS MAP API
# ============================================================

@app.route("/api/groundwater-stations", methods=["GET"])
def groundwater_stations():

    try:

        if groundwater_df.empty:
            return jsonify({
                "success": False,
                "error": "Groundwater dataset unavailable."
            }), 503

        stations = groundwater_df.sort_values(
            "observation_date"
        ).drop_duplicates(
            subset=[
                "Station",
                "District",
                "Latitude",
                "Longitude"
            ],
            keep="last"
        )

        results = []

        for _, row in stations.iterrows():

            results.append({
                "station": str(row["Station"]),
                "district": str(row["District"]),
                "tehsil": str(row.get("Tehsil", "")),
                "block": str(row.get("Block", "")),
                "village": str(row.get("Village", "")),
                "latitude": float(row["Latitude"]),
                "longitude": float(row["Longitude"]),
                "groundwater_level": float(
                    row[GROUNDWATER_LEVEL_COLUMN]
                ),
                "date": row["observation_date"].strftime("%d-%m-%Y")
            })

        return jsonify({
            "success": True,
            "total_stations": len(results),
            "stations": results
        })

    except Exception:
        app.logger.exception("Groundwater map error")

        return jsonify({
            "success": False,
            "error": "Unable to load groundwater stations."
        }), 500

# ============================================================
# 11. PREDICTION ROUTE
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        latitude = float(request.form.get("latitude", ""))
        longitude = float(request.form.get("longitude", ""))

        if not -90 <= latitude <= 90:
            raise ValueError("Latitude must be between -90 and 90.")

        if not -180 <= longitude <= 180:
            raise ValueError("Longitude must be between -180 and 180.")

        # Check Andhra Pradesh boundary
        if not is_inside_ap(latitude, longitude):

            return render_template(
                "index.html",
                error="Prediction is available only within Andhra Pradesh."
            )

        rainfall = float(request.form.get("rainfall", ""))
        soil_type = request.form.get("soil_type", "").strip()
        soil_permeability = request.form.get(
            "soil_permeability", ""
        ).strip()
        land_use = request.form.get("land_use", "").strip()

        # Get elevation and slope from form.
        # If missing, retrieve them automatically using coordinates.

        elevation_value = request.form.get("elevation", "").strip()
        slope_value = request.form.get("slope", "").strip()

        if elevation_value and slope_value:

            elevation = float(elevation_value)
            slope = float(slope_value)

        else:

            app.logger.info(
                "Elevation or slope missing from form. "
                "Retrieving terrain data for %s, %s",
                latitude,
                longitude
            )

            terrain = get_terrain_data(latitude, longitude)

            elevation = terrain["elevation"]
            slope = terrain["slope"]

        # Validate inputs

        if rainfall < 0:
            raise ValueError("Rainfall cannot be negative.")

        if not soil_type:
            raise ValueError("Please select a soil type.")

        if not 0 <= slope <= 90:
            raise ValueError("Slope must be between 0 and 90 degrees.")

        if soil_permeability not in {"Low", "Medium", "High"}:
            raise ValueError("Please select valid soil permeability.")

        if not land_use:
            raise ValueError("Please select land use.")

        # Prepare model input

        input_data = pd.DataFrame([{
            "latitude": latitude,
            "longitude": longitude,
            "rainfall": rainfall,
            "soil_type": soil_type,
            "elevation": elevation,
            "slope": slope,
            "soil_permeability": soil_permeability,
            "land_use": land_use
        }])

        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        probability_dict = dict(
            zip(model.classes_, probabilities)
        )

        confidence = round(
            float(probability_dict[prediction]) * 100,
            2
        )

        # Recommendation

        if prediction == "High":

            recommendation = (
                "The selected location appears suitable for borewell "
                "development. A detailed hydrogeological survey is "
                "recommended before drilling."
            )

        elif prediction == "Medium":

            recommendation = (
                "The selected location may be suitable for borewell "
                "development, but further groundwater assessment is "
                "recommended before drilling."
            )

        else:

            recommendation = (
                "The selected location appears less suitable for "
                "borewell development. Further groundwater and "
                "geological investigation is recommended."
            )

        input_summary = {
            "latitude": latitude,
            "longitude": longitude,
            "rainfall": rainfall,
            "soil_type": soil_type,
            "elevation": elevation,
            "slope": slope,
            "soil_permeability": soil_permeability,
            "land_use": land_use
        }

        return render_template(
            "index.html",
            prediction=prediction,
            confidence=confidence,
            recommendation=recommendation,
            input_summary=input_summary,
            prediction_class=str(prediction).lower(),
            selected_latitude=latitude,
            selected_longitude=longitude,
            selected_elevation=elevation,
            selected_slope=slope
        )

    except requests.RequestException:

        app.logger.exception("Terrain API failed during prediction")

        return render_template(
            "index.html",
            error=(
                "Unable to retrieve elevation or slope. "
                "Please select the location again and try."
            )
        )

    except Exception as exc:

        app.logger.exception("Prediction error: %s", exc)

        return render_template(
            "index.html",
            error=str(exc)
        )

# ============================================================
# 12. RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(debug=True)
