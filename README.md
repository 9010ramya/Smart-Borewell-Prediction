# Smart Borewell Prediction

## Project Description
Smart Borewell Prediction is an AI-based web application designed to help farmers identify suitable locations for borewell drilling using environmental and geographical parameters.

## Technologies Used
- Python
- Flask
- Machine Learning (Random Forest)
- HTML, CSS, JavaScript
- Leaflet Maps
- SQLite / MySQL

## Features
- Andhra Pradesh map with district boundaries
- Location selection restricted to Andhra Pradesh
- Automatic latitude and longitude detection
- Automatic elevation and slope retrieval
- Groundwater station information
- Borewell suitability prediction
- High, Medium and Low suitability results

## Project Structure
- `app.py` – Flask application
- `templates/` – HTML templates
- `static/` – CSS, maps and GeoJSON files
- `models/` – Machine learning model
- `train_model.py` – Model training
- `generate_dataset.py` – Dataset generation

## How to Run

1. Install Python.
2. Install the required packages:

   `pip install -r requirements.txt`

3. Run the application:

   `python app.py`

4. Open the browser:

   `http://127.0.0.1:5000`

## Project Objective
To provide farmers with useful information about borewell suitability before drilling and support better groundwater-related decisions.

## Developed Using
Python, Flask and Machine Learning.