# 🌍 Sustainable Festival Travel: Carbon Footprint & Journey Choices

> How do different travel choices change the carbon footprint of getting to a festival? This project combines
> journey records, emission factors and congestion factors to compare every mode of transport on CO2 and real
> travel time, and to test how much could be saved if people switched.
> Built on datasets provided by **National Highways** for the **DigData Career Challenge**, and extended into an
> interactive Streamlit app.

### 🔴 [Open the live interactive app](ADD-YOUR-STREAMLIT-LINK-HERE)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![R](https://img.shields.io/badge/R-276DC3?style=flat&logo=r&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-4B8BBE?style=flat)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat&logo=plotly&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

---

## 🎯 Research Question

How do different travel choices (mode of transport, car sharing, time of travel, weather and day of the week)
affect the carbon footprint and travel time of journeys to a festival, and which options give festival-goers the
best balance between low emissions and a reasonable journey?

---

## 🔍 Key Findings

| | Finding |
|---|---|
| 🚗 **Solo petrol cars dominate** | 41% of journeys but **74% of all CO2**, at **27.2 kg** per traveller per journey |
| 🌱 **Lowest-carbon options** | Shared electric car **3.4 kg**, bus **4.3 kg**, train **5.7 kg**: roughly 5 to 8 times lower than driving alone |
| 🚆 **Train gives the best balance** | Shortest congestion-adjusted journey (**1.54 h** vs **2.15 h** for a solo petrol car), because rail is not slowed by rain or road traffic |
| 👥 **Car sharing halves the footprint** | Sharing a petrol car cuts CO2 per person from 27.2 to 9.5 kg and reduces congestion delays |
| 📐 **Mode matters more than distance** | Mode and car sharing explain **78%** of the variation in a journey's CO2; distance alone explains **17%** |
| 🔄 **Biggest lever** | If every solo petrol driver took the train, total festival-travel CO2 would fall by **59%** |
| 👥 **Who travels makes little difference** | Mode choice is not significantly linked to age, origin city, weather or day (chi-square tests, all p > 0.2) |

Total footprint: **22.4 tonnes of CO2** across **1,480** cleaned journeys.

---

## 🖥️ Interactive App

| Tab | What you can do |
|---|---|
| 📌 **Overview** | Research question, key findings, share of journeys vs share of CO2 |
| 🏭 **Emissions by Mode** | Emission factors, CO2 per traveller, totals by mode, distance vs CO2 for every journey |
| ⏱️ **Travel Time & Congestion** | Congestion-adjusted travel times, CO2 vs time trade-off, weather and peak-time effects |
| 🧭 **Journey Planner** | Enter a trip (distance, time, weather, day, people sharing) and compare every option on CO2 and time |
| 🔄 **Modal-Shift Simulator** | Move solo drivers to train, bus, car sharing or electric cars and see the CO2 saved |
| 👥 **Who Travels How** | Mode share and CO2 by origin, age group, weather, day and peak time |
| 📐 **Statistics** | What drives CO2 (R² decomposition), chi-square tests of travel choices |
| 🧹 **Data Quality & Methods** | Cleaning log, corrections to the original analysis, assumptions, CSV download |

---

## ⚙️ Methodology

```
Festival journeys (1,500 records) + Emission factors (7 modes) + Congestion factors (4 tables)
        ↓
Cleaning: remove missing modes, negative distances and an implausible 76-mile "walk" → 1,480 journeys
        ↓
Emissions: distance × grams CO2 per passenger-mile (car factor divided by the number of people sharing)
        ↓
Congestion-adjusted time: base time × peak multiplier × (1 + weather + car-sharing + weekend effects)
        ↓
Analysis: footprint by mode and group, CO2 vs time trade-off, R² decomposition, chi-square tests
        ↓
Interactive tools: journey planner and modal-shift scenario simulator
```

---

## 🧹 Validation of the Original Analysis

Revisiting the original R and Python analysis showed several issues, now corrected:

| Topic | Original | Corrected |
|---|---|---|
| Joining journeys to emission factors | Mode names did not match (e.g. "Petrol Car" vs "Petrol Car (Solo Travel)"), so car journeys had no emission value | Each journey mapped to the right factor, including solo vs shared cars |
| Most eco-friendly mode | Bus (cars were missing from the comparison) | Shared electric car, bus and train are all low; solo petrol car is highest by far |
| Units | Totals labelled kg CO2 (values were grams) | Converted to kg |
| Travel time | Read as minutes; "Walk" reported as fastest | Read as hours; the single 76-mile "walk" removed as implausible |
| Congestion factors | Loaded but not used | Applied to give congestion-adjusted travel times |
| Regression | Distance ~ Emissions, R² 0.87 | That regression is circular, because emissions are calculated from distance. Replaced with an R² decomposition and chi-square tests |

---

## 🗂️ Repository Structure

```
sustainable_travel/
├── app.py                              # Streamlit app
├── travel_core.py                      # data cleaning, emissions and congestion calculations
├── requirements.txt
├── .streamlit/config.toml              # app theme
├── Festival_journeys dataset.xlsx      # 1,500 journey records (National Highways)
├── Emissions dataset.xlsx              # g CO2 per passenger-mile by mode
├── Congestion Factor dataset.xlsx      # peak, weather, car-sharing and weekend factors
├── Sustainable_travel_insights.pdf     # original challenge report (R and Python code)
└── README.md
```

---

## 🚀 Run Locally

```bash
git clone https://github.com/anujag14/sustainable_travel.git
cd sustainable_travel
pip install -r requirements.txt
streamlit run app.py
```

---

## ⚠️ Limitations

- The datasets were provided by National Highways for the DigData Career Challenge. They are challenge datasets
  designed for the exercise, so the results illustrate the method rather than describe measured UK travel.
- Emissions are one-way, per traveller, and cover CO2 only.
- A blank car-sharing value for a car is treated as solo travel.

---

## 📊 Data Source

Festival journeys, emission factors and congestion factors provided by **National Highways** for the
**DigData Career Challenge**. This is an independent analysis and is not affiliated with or endorsed by
National Highways.

---

## 👩‍💻 Author

**Anuja Gaikwad**, MSc Data Science (Distinction), Coventry University
📧 anujag1430@gmail.com &nbsp;|&nbsp; 🔗 [LinkedIn](https://www.linkedin.com/in/anujagaikwad) &nbsp;|&nbsp; 🐙 [GitHub](https://github.com/anujag14)

## 📄 License

MIT License. Free to use and adapt with attribution.




