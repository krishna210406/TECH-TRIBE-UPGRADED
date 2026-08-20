import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium import plugins
from streamlit_folium import st_folium
import requests
import plotly.graph_objects as go
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
import math
import random
import time


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="RouteFlow AI | Last-Mile Delivery Optimizer",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM UI
# ============================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 10% 10%,
        rgba(0, 229, 255, 0.10),
        transparent 30%),

        radial-gradient(circle at 90% 20%,
        rgba(0, 255, 148, 0.08),
        transparent 25%),

        linear-gradient(
        135deg,
        #030914,
        #071827,
        #030914
        );
}

.main-title {
    font-size: 52px;
    font-weight: 900;
    background:
        linear-gradient(
        90deg,
        #00E5FF,
        #00FF94
        );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #9fb3c8;
    font-size: 17px;
    margin-bottom: 25px;
}

.metric-card {
    background:
        linear-gradient(
        145deg,
        rgba(20, 42, 64, 0.95),
        rgba(5, 16, 30, 0.95)
        );

    padding: 18px;
    border-radius: 18px;

    border:
        1px solid
        rgba(0, 229, 255, 0.22);

    text-align: center;

    box-shadow:
        0px 8px 30px
        rgba(0, 0, 0, 0.25);
}

.metric-title {
    color: #93a9be;
    font-size: 13px;
    font-weight: 700;
}

.metric-value {
    font-size: 26px;
    font-weight: 900;
    color: #00E5FF;
}

.section-title {
    font-size: 27px;
    font-weight: 800;
    margin-top: 20px;
    margin-bottom: 15px;
}

div[data-testid="stSidebar"] {
    background: #06111f;
}

.stButton > button {
    width: 100%;
    min-height: 44px;
    border-radius: 12px;
    font-weight: 800;

    background:
        linear-gradient(
        90deg,
        #00c6ff,
        #00ff94
        );

    color: #001018;
    border: none;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================

if "locations" not in st.session_state:
    st.session_state.locations = []

if "route_result" not in st.session_state:
    st.session_state.route_result = None


# ============================================================
# GEOCODING
# ============================================================

@st.cache_data(
    show_spinner=False
)
def geocode_location(query):

    try:

        geolocator = Nominatim(
            user_agent="routeflow_ai"
        )

        geocode = RateLimiter(
            geolocator.geocode,
            min_delay_seconds=1
        )

        location = geocode(query)

        if location:

            return {
                "name": location.address,
                "lat": location.latitude,
                "lon": location.longitude
            }

    except Exception:
        pass

    return None


# ============================================================
# HAVERSINE DISTANCE
# ============================================================

def haversine(coord1, coord2):

    lat1, lon1 = coord1
    lat2, lon2 = coord2

    radius = 6371

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)

    dphi = math.radians(
        lat2 - lat1
    )

    dlambda = math.radians(
        lon2 - lon1
    )

    a = (
        math.sin(dphi / 2) ** 2
        +
        math.cos(phi1)
        *
        math.cos(phi2)
        *
        math.sin(dlambda / 2) ** 2
    )

    c = (
        2
        *
        math.atan2(
            math.sqrt(a),
            math.sqrt(1 - a)
        )
    )

    return radius * c


# ============================================================
# FAST DISTANCE MATRIX
# ============================================================

def create_fast_distance_matrix(
    locations
):

    n = len(locations)

    matrix = np.zeros(
        (n, n)
    )

    ROAD_FACTOR = 1.25

    for i in range(n):

        for j in range(
            i + 1,
            n
        ):

            start = (
                locations[i]["lat"],
                locations[i]["lon"]
            )

            end = (
                locations[j]["lat"],
                locations[j]["lon"]
            )

            distance = (
                haversine(
                    start,
                    end
                )
                *
                ROAD_FACTOR
            )

            matrix[i][j] = distance
            matrix[j][i] = distance

    return matrix


# ============================================================
# ROUTE DISTANCE
# ============================================================

def route_distance(
    route,
    matrix
):

    total = 0

    for i in range(
        len(route) - 1
    ):

        total += (
            matrix[
                route[i]
            ][
                route[i + 1]
            ]
        )

    return total


# ============================================================
# NEAREST NEIGHBOR
# ============================================================

def nearest_neighbor(
    matrix,
    start=0
):

    n = len(matrix)

    unvisited = set(
        range(n)
    )

    unvisited.remove(start)

    route = [start]

    current = start

    while unvisited:

        next_node = min(
            unvisited,
            key=lambda node:
            matrix[current][node]
        )

        route.append(
            next_node
        )

        unvisited.remove(
            next_node
        )

        current = next_node

    return route


# ============================================================
# TIME LIMITED 2-OPT
# ============================================================

def two_opt_time_limited(
    route,
    matrix,
    deadline
):

    best_route = route[:]

    best_distance = route_distance(
        best_route,
        matrix
    )

    possibilities_checked = 0
    improvements = 0

    improved = True

    while improved:

        if (
            time.perf_counter()
            >= deadline
        ):
            break

        improved = False

        for i in range(
            1,
            len(best_route) - 2
        ):

            if (
                time.perf_counter()
                >= deadline
            ):

                return (
                    best_route,
                    best_distance,
                    possibilities_checked,
                    improvements
                )

            for j in range(
                i + 1,
                len(best_route) - 1
            ):

                if (
                    time.perf_counter()
                    >= deadline
                ):

                    return (
                        best_route,
                        best_distance,
                        possibilities_checked,
                        improvements
                    )

                if j - i == 1:
                    continue

                possibilities_checked += 1

                new_route = (
                    best_route[:i]
                    +
                    best_route[i:j][::-1]
                    +
                    best_route[j:]
                )

                new_distance = (
                    route_distance(
                        new_route,
                        matrix
                    )
                )

                if (
                    new_distance
                    < best_distance
                ):

                    best_route = new_route

                    best_distance = (
                        new_distance
                    )

                    improvements += 1

                    improved = True

    return (
        best_route,
        best_distance,
        possibilities_checked,
        improvements
    )


# ============================================================
# MAIN ROUTE OPTIMIZER
# ============================================================

def optimize_route(
    locations,
    time_limit=60
):

    start_time = (
        time.perf_counter()
    )

    deadline = (
        start_time
        +
        time_limit
    )

    matrix = (
        create_fast_distance_matrix(
            locations
        )
    )

    n = len(locations)

    original_order = list(
        range(n)
    )

    original_distance = (
        route_distance(
            original_order,
            matrix
        )
    )

    initial_route = (
        nearest_neighbor(
            matrix,
            start=0
        )
    )

    (
        best_route,
        best_distance,
        possibilities_checked,
        improvements
    ) = two_opt_time_limited(

        initial_route,
        matrix,
        deadline
    )

    restart_count = 1

    while (
        time.perf_counter()
        < deadline
        and n > 4
    ):

        candidate = [0]

        remaining = list(
            range(1, n)
        )

        random.shuffle(
            remaining
        )

        candidate.extend(
            remaining
        )

        (
            candidate_route,
            candidate_distance,
            checked,
            improved_count
        ) = two_opt_time_limited(

            candidate,
            matrix,
            deadline
        )

        possibilities_checked += (
            checked
        )

        improvements += (
            improved_count
        )

        restart_count += 1

        if (
            candidate_distance
            < best_distance
        ):

            best_route = (
                candidate_route
            )

            best_distance = (
                candidate_distance
            )

    elapsed = (
        time.perf_counter()
        -
        start_time
    )

    return {

        "matrix":
            matrix,

        "original_order":
            original_order,

        "optimized_order":
            best_route,

        "original_distance":
            original_distance,

        "optimized_distance":
            best_distance,

        "possibilities_checked":
            possibilities_checked,

        "improvements":
            improvements,

        "restarts":
            restart_count,

        "optimization_time":
            elapsed,

        "time_limit":
            time_limit

    }


# ============================================================
# PACKAGE DISTRIBUTION
# ============================================================

def distribute_packages(
    total_packages,
    number_of_locations
):

    if (
        number_of_locations <= 0
    ):
        return []

    number_of_locations = min(
        total_packages,
        number_of_locations
    )

    packages = [

        1

        for _ in range(
            number_of_locations
        )

    ]

    remaining = (
        total_packages
        -
        number_of_locations
    )

    while remaining > 0:

        index = random.randint(
            0,
            number_of_locations - 1
        )

        packages[index] += 1

        remaining -= 1

    random.shuffle(
        packages
    )

    return packages


# ============================================================
# RANDOM DESTINATIONS
# ============================================================

def generate_random_destinations(
    center_lat,
    center_lon,
    total_packages,
    number_of_locations,
    radius_km
):

    package_distribution = (
        distribute_packages(
            total_packages,
            number_of_locations
        )
    )

    destinations = []

    for i in range(
        number_of_locations
    ):

        distance = (
            radius_km
            *
            math.sqrt(
                random.random()
            )
        )

        angle = random.uniform(
            0,
            2 * math.pi
        )

        delta_lat = (
            distance
            *
            math.cos(angle)
        ) / 111

        delta_lon = (
            distance
            *
            math.sin(angle)
        ) / (
            111
            *
            math.cos(
                math.radians(
                    center_lat
                )
            )
        )

        lat = (
            center_lat
            +
            delta_lat
        )

        lon = (
            center_lon
            +
            delta_lon
        )

        destinations.append({

            "name":
                f"Random Delivery {i + 1}",

            "lat":
                lat,

            "lon":
                lon,

            "packages":
                package_distribution[i]

        })

    return destinations


# ============================================================
# TRAFFIC SIMULATION
# ============================================================

def get_traffic_multiplier(
    level
):

    traffic = {

        "🟢 Light":
            1.0,

        "🟡 Moderate":
            1.25,

        "🟠 Heavy":
            1.60,

        "🔴 Severe":
            2.00

    }

    return traffic.get(
        level,
        1.0
    )


# ============================================================
# LIVE WEATHER API
# ============================================================

@st.cache_data(
    ttl=300,
    show_spinner=False
)
def get_weather(
    lat,
    lon
):

    try:

        url = (
            "https://api.open-meteo.com/"
            "v1/forecast"
        )

        params = {

            "latitude":
                lat,

            "longitude":
                lon,

            "current":
                (
                    "temperature_2m,"
                    "apparent_temperature,"
                    "precipitation,"
                    "rain,"
                    "weather_code,"
                    "cloud_cover,"
                    "wind_speed_10m,"
                    "wind_gusts_10m"
                ),

            "hourly":
                (
                    "precipitation_probability,"
                    "visibility,"
                    "weather_code"
                ),

            "timezone":
                "auto"

        }

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        current = data.get(
            "current",
            {}
        )

        return {

            "temperature":
                current.get(
                    "temperature_2m",
                    0
                ),

            "feels_like":
                current.get(
                    "apparent_temperature",
                    0
                ),

            "precipitation":
                current.get(
                    "precipitation",
                    0
                ),

            "rain":
                current.get(
                    "rain",
                    0
                ),

            "weather_code":
                current.get(
                    "weather_code",
                    0
                ),

            "cloud_cover":
                current.get(
                    "cloud_cover",
                    0
                ),

            "wind_speed":
                current.get(
                    "wind_speed_10m",
                    0
                ),

            "wind_gusts":
                current.get(
                    "wind_gusts_10m",
                    0
                )

        }

    except Exception:

        return None


# ============================================================
# WEATHER DESCRIPTION
# ============================================================

def get_weather_description(
    code
):

    weather_codes = {

        0:
            "☀️ Clear Sky",

        1:
            "🌤️ Mainly Clear",

        2:
            "⛅ Partly Cloudy",

        3:
            "☁️ Overcast",

        45:
            "🌫️ Foggy",

        48:
            "🌫️ Rime Fog",

        51:
            "🌦️ Light Drizzle",

        53:
            "🌦️ Moderate Drizzle",

        55:
            "🌧️ Heavy Drizzle",

        61:
            "🌦️ Light Rain",

        63:
            "🌧️ Moderate Rain",

        65:
            "🌧️ Heavy Rain",

        71:
            "🌨️ Light Snow",

        73:
            "🌨️ Moderate Snow",

        75:
            "❄️ Heavy Snow",

        80:
            "🌦️ Rain Showers",

        81:
            "🌧️ Moderate Showers",

        82:
            "⛈️ Heavy Showers",

        95:
            "⛈️ Thunderstorm",

        96:
            "⛈️ Thunderstorm with Hail",

        99:
            "⛈️ Severe Thunderstorm"

    }

    return weather_codes.get(
        code,
        "🌡️ Unknown"
    )


# ============================================================
# WEATHER IMPACT
# ============================================================

def get_weather_multiplier(
    weather
):

    if weather is None:

        return (
            1.0,
            "⚠️ Weather unavailable"
        )

    code = (
        weather["weather_code"]
    )

    wind = (
        weather["wind_speed"]
    )

    gusts = (
        weather["wind_gusts"]
    )

    if code in [
        95,
        96,
        99
    ]:

        return (
            1.80,
            "⛈️ Severe weather detected"
        )

    elif code in [
        65,
        82
    ]:

        return (
            1.50,
            "🌧️ Heavy rain detected"
        )

    elif code in [
        63,
        81
    ]:

        return (
            1.30,
            "🌧️ Moderate rain detected"
        )

    elif code in [
        51,
        53,
        55,
        61,
        80
    ]:

        return (
            1.15,
            "🌦️ Light rain detected"
        )

    elif code in [
        45,
        48
    ]:

        return (
            1.35,
            "🌫️ Fog detected"
        )

    elif (
        wind > 60
        or gusts > 80
    ):

        return (
            1.25,
            "💨 Strong wind detected"
        )

    return (
        1.0,
        "✅ Weather conditions are good"
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title(
        "🚚 RouteFlow AI"
    )

    st.markdown("---")

    st.subheader(
        "🚚 Vehicle Settings"
    )

    fuel_efficiency = (
        st.number_input(
            "⛽ Mileage (km/L)",
            min_value=1.0,
            max_value=100.0,
            value=15.0
        )
    )

    fuel_price = (
        st.number_input(
            "💰 Fuel Price (₹/L)",
            min_value=1.0,
            value=100.0
        )
    )

    vehicle_capacity = (
        st.number_input(
            "📦 Vehicle Capacity",
            min_value=1,
            value=100
        )
    )


    st.markdown("---")

    st.subheader(
        "⚡ Optimization"
    )

    optimization_time_limit = (
        st.slider(
            "Maximum Optimization Time",
            5,
            60,
            60
        )
    )


    st.markdown("---")

    st.subheader(
        "🚦 Traffic"
    )

    traffic_enabled = (
        st.toggle(
            "Enable Traffic Simulation",
            value=True
        )
    )

    traffic_level = (
        st.select_slider(
            "Traffic Level",
            options=[

                "🟢 Light",
                "🟡 Moderate",
                "🟠 Heavy",
                "🔴 Severe"

            ],

            value="🟡 Moderate"
        )
    )

    if traffic_enabled:

        traffic_multiplier = (
            get_traffic_multiplier(
                traffic_level
            )
        )

    else:

        traffic_multiplier = 1.0


    st.markdown("---")

    st.subheader(
        "🎲 Random Package Locations"
    )

    total_packages_input = (
        st.number_input(
            "📦 Total Packages Ordered",
            min_value=1,
            max_value=500,
            value=20
        )
    )

    number_of_locations_input = (
        st.number_input(
            "📍 Number of Delivery Locations",
            min_value=1,
            max_value=200,
            value=10
        )
    )

    delivery_radius = (
        st.slider(
            "🗺️ Delivery Radius (KM)",
            1,
            100,
            10
        )
    )

    if st.button(
        "🎲 Generate Random Locations"
    ):

        if (
            len(
                st.session_state.locations
            )
            == 0
        ):

            st.warning(
                "Add the START location first."
            )

        else:

            start = (
                st.session_state.locations[0]
            )

            actual_locations = min(
                total_packages_input,
                number_of_locations_input
            )

            destinations = (
                generate_random_destinations(

                    start["lat"],

                    start["lon"],

                    total_packages_input,

                    actual_locations,

                    delivery_radius

                )
            )

            st.session_state.locations = [
                start
            ]

            st.session_state.locations.extend(
                destinations
            )

            st.session_state.route_result = None

            st.rerun()


    st.markdown("---")

    st.subheader(
        "📍 Add Location"
    )

    location_query = (
        st.text_input(
            "Search location"
        )
    )

    package_count = (
        st.number_input(
            "Packages at this location",
            min_value=0,
            value=1
        )
    )

    if st.button(
        "➕ Search and Add"
    ):

        if location_query:

            with st.spinner(
                "Searching..."
            ):

                result = (
                    geocode_location(
                        location_query
                    )
                )

            if result:

                if (
                    len(
                        st.session_state.locations
                    )
                    == 0
                ):

                    result["packages"] = 0

                else:

                    result["packages"] = (
                        package_count
                    )

                st.session_state.locations.append(
                    result
                )

                st.session_state.route_result = None

                st.rerun()

            else:

                st.error(
                    "Location not found."
                )


    st.markdown("---")

    st.subheader(
        "📌 Current Stops"
    )

    if st.session_state.locations:

        for index, location in enumerate(
            st.session_state.locations
        ):

            if index == 0:

                st.caption(
                    f"🏠 START: "
                    f"{location['name'][:35]}"
                )

            else:

                st.caption(
                    f"📍 Stop {index}: "
                    f"{location['name'][:25]} "
                    f"| 📦 "
                    f"{location.get('packages', 1)}"
                )


    if st.button(
        "🗑️ Clear All"
    ):

        st.session_state.locations = []

        st.session_state.route_result = None

        st.rerun()


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">
    🚚 RouteFlow AI
    </div>

    <div class="subtitle">

    Intelligent Last-Mile Delivery Optimization

    • TSP Heuristics
    • Packages
    • Traffic
    • Weather
    • Satellite Maps

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MAP CENTER
# ============================================================

if st.session_state.locations:

    center_lat = np.mean([
        loc["lat"]
        for loc
        in st.session_state.locations
    ])

    center_lon = np.mean([
        loc["lon"]
        for loc
        in st.session_state.locations
    ])

    zoom_level = 11

else:

    center_lat = 20.5937
    center_lon = 78.9629

    zoom_level = 5


# ============================================================
# CREATE MAP
# ============================================================

m = folium.Map(

    location=[
        center_lat,
        center_lon
    ],

    zoom_start=zoom_level,

    tiles=None,

    control_scale=True
)


folium.TileLayer(
    "OpenStreetMap",
    name="🗺️ Street"
).add_to(m)


folium.TileLayer(

    tiles=(
        "https://server.arcgisonline.com/"
        "ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/"
        "{z}/{y}/{x}"
    ),

    attr="Esri World Imagery",

    name="🛰️ Satellite"

).add_to(m)


plugins.Fullscreen().add_to(m)

plugins.LocateControl().add_to(m)

folium.LayerControl().add_to(m)


# ============================================================
# MAP MARKERS
# ============================================================

for index, location in enumerate(
    st.session_state.locations
):

    if index == 0:

        color = "blue"
        icon = "home"
        label = "START"

    else:

        color = "green"
        icon = "truck"
        label = f"STOP {index}"

    folium.Marker(

        location=[
            location["lat"],
            location["lon"]
        ],

        popup=(
            f"<b>{label}</b><br>"
            f"{location['name']}<br>"
            f"📦 {location.get('packages', 0)} packages"
        ),

        icon=folium.Icon(
            color=color,
            icon=icon,
            prefix="fa"
        )

    ).add_to(m)


# ============================================================
# DRAW OPTIMIZED ROUTE
# ============================================================

if st.session_state.route_result:

    optimized_order = (
        st.session_state.route_result[
            "optimized_order"
        ]
    )

    route_coordinates = [

        (
            st.session_state.locations[i]["lat"],
            st.session_state.locations[i]["lon"]
        )

        for i
        in optimized_order

    ]

    folium.PolyLine(

        route_coordinates,

        color="#00ff94",

        weight=6,

        opacity=0.9,

        tooltip="Optimized Route"

    ).add_to(m)


# ============================================================
# MAP
# ============================================================

st.markdown(
    '<div class="section-title">'
    '🗺️ Interactive Delivery Map'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    "Add the warehouse/start location first. "
    "Then add destinations manually, click on the map, "
    "or generate random locations."
)

map_data = st_folium(

    m,

    height=650,

    use_container_width=True
)


# ============================================================
# ADD CLICKED LOCATION
# ============================================================

if (
    map_data
    and map_data.get("last_clicked")
):

    clicked = (
        map_data["last_clicked"]
    )

    st.info(
        f"📍 Selected: "
        f"{clicked['lat']:.6f}, "
        f"{clicked['lng']:.6f}"
    )

    clicked_packages = (
        st.number_input(
            "Packages for clicked location",
            min_value=1,
            value=1
        )
    )

    if st.button(
        "➕ Add Clicked Destination"
    ):

        st.session_state.locations.append({

            "name":
                f"Map Location "
                f"{len(st.session_state.locations) + 1}",

            "lat":
                clicked["lat"],

            "lon":
                clicked["lng"],

            "packages":
                clicked_packages

        })

        st.session_state.route_result = None

        st.rerun()


# ============================================================
# OPTIMIZE BUTTON
# ============================================================

st.markdown("---")

optimize_button = st.button(
    "🚀 OPTIMIZE DELIVERY ROUTE"
)


if optimize_button:

    if (
        len(
            st.session_state.locations
        )
        < 2
    ):

        st.warning(
            "Add a START location and "
            "at least one destination."
        )

    else:

        status = st.empty()

        status.info(
            f"🧠 Optimizing for up to "
            f"{optimization_time_limit} seconds..."
        )

        with st.spinner(
            "Finding the best route..."
        ):

            result = optimize_route(

                st.session_state.locations,

                optimization_time_limit

            )

        st.session_state.route_result = (
            result
        )

        status.success(
            f"✅ Best route found in "
            f"{result['optimization_time']:.2f} seconds"
        )

        time.sleep(0.5)

        st.rerun()


# ============================================================
# RESULTS
# ============================================================

if st.session_state.route_result:

    result = (
        st.session_state.route_result
    )

    original_distance = (
        result["original_distance"]
    )

    optimized_distance = (
        result["optimized_distance"]
    )


    # ========================================================
    # WEATHER
    # ========================================================

    start_location = (
        st.session_state.locations[0]
    )

    weather = get_weather(

        start_location["lat"],

        start_location["lon"]

    )

    weather_multiplier = 1.0

    st.markdown(
        '<div class="section-title">'
        '🌦️ Live Weather Analysis'
        '</div>',
        unsafe_allow_html=True
    )

    if weather:

        (
            weather_multiplier,
            weather_status
        ) = get_weather_multiplier(
            weather
        )

        weather_description = (
            get_weather_description(
                weather["weather_code"]
            )
        )

        w1, w2, w3, w4, w5 = (
            st.columns(5)
        )

        w1.metric(
            "🌡️ Temperature",
            f"{weather['temperature']} °C"
        )

        w2.metric(
            "🤔 Feels Like",
            f"{weather['feels_like']} °C"
        )

        w3.metric(
            "🌧️ Rain",
            f"{weather['rain']} mm"
        )

        w4.metric(
            "💨 Wind",
            f"{weather['wind_speed']} km/h"
        )

        w5.metric(
            "💨 Gusts",
            f"{weather['wind_gusts']} km/h"
        )

        st.info(
            f"{weather_description} — "
            f"{weather_status}"
        )

    else:

        st.warning(
            "⚠️ Weather data unavailable."
        )


    # ========================================================
    # TIME CALCULATION
    # ========================================================

    average_speed = 35

    original_time = (
        original_distance
        /
        average_speed
    ) * 60

    optimized_time = (
        optimized_distance
        /
        average_speed
    ) * 60


    # ========================================================
    # TRAFFIC + WEATHER ETA
    # ========================================================

    original_adjusted_time = (

        original_time

        *
        traffic_multiplier

        *
        weather_multiplier

    )

    optimized_adjusted_time = (

        optimized_time

        *
        traffic_multiplier

        *
        weather_multiplier

    )


    # ========================================================
    # SAVINGS
    # ========================================================

    distance_saved = max(

        0,

        original_distance
        -
        optimized_distance

    )

    time_saved = max(

        0,

        original_adjusted_time
        -
        optimized_adjusted_time

    )

    original_fuel = (
        original_distance
        /
        fuel_efficiency
    )

    optimized_fuel = (
        optimized_distance
        /
        fuel_efficiency
    )

    fuel_saved = max(

        0,

        original_fuel
        -
        optimized_fuel

    )

    money_saved = (
        fuel_saved
        *
        fuel_price
    )

    efficiency = 0

    if original_distance > 0:

        efficiency = (
            distance_saved
            /
            original_distance
        ) * 100


    # ========================================================
    # PACKAGE INFORMATION
    # ========================================================

    total_packages = sum(

        location.get(
            "packages",
            1
        )

        for location
        in st.session_state.locations[1:]

    )

    capacity_used = (
        total_packages
        /
        vehicle_capacity
    ) * 100


    # ========================================================
    # OPTIMIZATION PERFORMANCE
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '⚡ Optimization Performance'
        '</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = (
        st.columns(4)
    )

    c1.metric(
        "⏱ Optimization Time",
        f"{result['optimization_time']:.2f} sec"
    )

    c2.metric(
        "🧠 Possibilities Checked",
        f"{result['possibilities_checked']:,}"
    )

    c3.metric(
        "🔄 Improvements",
        f"{result['improvements']:,}"
    )

    c4.metric(
        "🔁 Search Restarts",
        result["restarts"]
    )


    # ========================================================
    # TRAFFIC STATUS
    # ========================================================

    st.markdown(
        "### 🚦 Traffic Status"
    )

    st.metric(
        "Current Traffic",
        traffic_level
        if traffic_enabled
        else "Traffic Disabled"
    )


    # ========================================================
    # MAIN SAVINGS
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '📊 Delivery Savings'
        '</div>',
        unsafe_allow_html=True
    )

    cols = st.columns(6)

    metrics = [

        (
            "📏 Distance Saved",
            f"{distance_saved:.2f} km"
        ),

        (
            "⏱ Time Saved",
            f"{time_saved:.1f} min"
        ),

        (
            "⛽ Fuel Saved",
            f"{fuel_saved:.2f} L"
        ),

        (
            "💰 Cost Saved",
            f"₹{money_saved:.2f}"
        ),

        (
            "⚡ Efficiency",
            f"{efficiency:.1f}%"
        ),

        (
            "📦 Packages",
            total_packages
        )

    ]

    for column, metric in zip(
        cols,
        metrics
    ):

        with column:

            st.markdown(

                f"""
                <div class="metric-card">

                    <div class="metric-title">
                        {metric[0]}
                    </div>

                    <div class="metric-value">
                        {metric[1]}
                    </div>

                </div>
                """,

                unsafe_allow_html=True
            )


    # ========================================================
    # VEHICLE CAPACITY
    # ========================================================

    st.markdown(
        "### 🚚 Vehicle Capacity"
    )

    v1, v2, v3, v4 = (
        st.columns(4)
    )

    v1.metric(
        "Total Packages",
        total_packages
    )

    v2.metric(
        "Vehicle Capacity",
        vehicle_capacity
    )

    v3.metric(
        "Capacity Used",
        f"{capacity_used:.1f}%"
    )

    v4.metric(
        "Remaining Capacity",
        max(
            0,
            vehicle_capacity
            -
            total_packages
        )
    )

    if (
        total_packages
        >
        vehicle_capacity
    ):

        st.error(
            "🚨 Vehicle capacity exceeded!"
        )

    elif (
        capacity_used
        > 90
    ):

        st.warning(
            "⚠️ Vehicle is almost full."
        )

    else:

        st.success(
            "✅ Vehicle capacity is sufficient."
        )


    # ========================================================
    # ROUTE COMPARISON
    # ========================================================

    st.markdown(
        "### 📈 Route Comparison"
    )

    r1, r2, r3, r4 = (
        st.columns(4)
    )

    r1.metric(
        "Original Distance",
        f"{original_distance:.2f} km"
    )

    r2.metric(
        "Optimized Distance",
        f"{optimized_distance:.2f} km"
    )

    r3.metric(
        "Original ETA",
        f"{original_adjusted_time:.1f} min"
    )

    r4.metric(
        "Optimized ETA",
        f"{optimized_adjusted_time:.1f} min"
    )


    # ========================================================
    # DISTANCE CHART
    # ========================================================

    chart1, chart2 = (
        st.columns(2)
    )

    with chart1:

        fig_distance = go.Figure()

        fig_distance.add_trace(
            go.Bar(

                x=[
                    "Original",
                    "Optimized"
                ],

                y=[
                    original_distance,
                    optimized_distance
                ],

                text=[
                    f"{original_distance:.2f} km",
                    f"{optimized_distance:.2f} km"
                ],

                textposition="auto"

            )
        )

        fig_distance.update_layout(

            title=
            "📏 Distance Comparison",

            template=
            "plotly_dark",

            height=400

        )

        st.plotly_chart(
            fig_distance,
            use_container_width=True
        )


    with chart2:

        fig_time = go.Figure()

        fig_time.add_trace(
            go.Bar(

                x=[
                    "Original",
                    "Optimized"
                ],

                y=[
                    original_adjusted_time,
                    optimized_adjusted_time
                ],

                text=[
                    f"{original_adjusted_time:.1f} min",
                    f"{optimized_adjusted_time:.1f} min"
                ],

                textposition="auto"

            )
        )

        fig_time.update_layout(

            title=
            "⏱️ Traffic + Weather ETA",

            template=
            "plotly_dark",

            height=400

        )

        st.plotly_chart(
            fig_time,
            use_container_width=True
        )


    # ========================================================
    # PACKAGE DISTRIBUTION
    # ========================================================

    package_labels = []

    package_values = []

    for i, location in enumerate(

        st.session_state.locations[1:]

    ):

        package_labels.append(
            f"Stop {i + 1}"
        )

        package_values.append(

            location.get(
                "packages",
                1
            )

        )

    if package_values:

        fig_packages = go.Figure(

            data=[

                go.Pie(

                    labels=
                    package_labels,

                    values=
                    package_values,

                    hole=0.55

                )

            ]

        )

        fig_packages.update_layout(

            title=
            "📦 Package Distribution",

            template=
            "plotly_dark",

            height=450

        )

        st.plotly_chart(

            fig_packages,

            use_container_width=True

        )


    # ========================================================
    # DELIVERY SEQUENCE
    # ========================================================

    st.markdown(
        "### 📍 Optimized Delivery Sequence"
    )

    rows = []

    for sequence, index in enumerate(

        result["optimized_order"]

    ):

        location = (
            st.session_state.locations[
                index
            ]
        )

        if sequence == 0:

            location_type = "START"

            packages = 0

        else:

            location_type = "DELIVERY"

            packages = location.get(
                "packages",
                1
            )

        rows.append({

            "Sequence":
                sequence + 1,

            "Type":
                location_type,

            "Location":
                location["name"],

            "Packages":
                packages,

            "Latitude":
                round(
                    location["lat"],
                    6
                ),

            "Longitude":
                round(
                    location["lon"],
                    6
                )

        })

    route_df = pd.DataFrame(
        rows
    )

    st.dataframe(
        route_df,
        use_container_width=True
    )


    # ========================================================
    # DOWNLOAD CSV
    # ========================================================

    csv = (
        route_df
        .to_csv(
            index=False
        )
        .encode(
            "utf-8"
        )
    )

    st.download_button(

        label=
        "📥 Download Optimized Route CSV",

        data=
        csv,

        file_name=
        "optimized_delivery_route.csv",

        mime=
        "text/csv"

    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <center>

    <b>🚚 RouteFlow AI</b>

    <br>

    Intelligent Last-Mile Delivery Optimization

    <br>

    📦 Packages
    • 🧠 TSP
    • ⚡ 60-Second Optimization
    • 🚦 Traffic
    • 🌦️ Weather
    • 🗺️ Satellite

    </center>
    """,
    unsafe_allow_html=True
)