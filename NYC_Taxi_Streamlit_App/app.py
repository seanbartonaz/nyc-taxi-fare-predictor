from datetime import date, time
from pathlib import Path
import pandas as pd
import streamlit as st
from predictor import load_model, predict

st.set_page_config(page_title='NYC Yellow Taxi Fare Predictor', page_icon='🚕', layout='wide')
st.title('🚕 NYC Yellow Taxi Fare Predictor')
st.caption('Team The Office | MIS 545 | XGBoost pre-trip fare estimation')
st.markdown('### Know before you ride')
st.write('Estimate a yellow taxi fare using pickup and drop-off zones and the planned pickup time. No actual trip distance or duration is required.')

@st.cache_resource
def get_model():
    return load_model()

@st.cache_data
def get_zones():
    local = Path(__file__).with_name('taxi_zone_lookup.csv')
    try:
        df = pd.read_csv(local if local.exists() else 'https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv')
        return {int(r.LocationID): f'{r.Zone} — {r.Borough} ({r.LocationID})' for r in df.itertuples() if 1 <= int(r.LocationID) <= 263}, True
    except Exception:
        labels = {230:'Times Sq/Theatre District',132:'JFK Airport',43:'Central Park',1:'Newark Airport',138:'LaGuardia Airport',237:'Upper East Side South',88:'Financial District South'}
        return {i:f'{labels.get(i, "TLC zone")} ({i})' for i in range(1,264)}, False

model = get_model()
zones, complete = get_zones()
if not complete:
    st.info('Full TLC zone lookup unavailable. Demo locations and numeric zone IDs are available. Add taxi_zone_lookup.csv to the repository for all zone names.')
ids = sorted(zones, key=lambda i: zones[i])
with st.form('trip'):
    a,b = st.columns(2)
    pickup = a.selectbox('Pickup zone', ids, index=ids.index(230), format_func=zones.get)
    dropoff = b.selectbox('Drop-off zone', ids, index=ids.index(132), format_func=zones.get)
    day = a.date_input('Pickup date', date(2026,5,20))
    clock = b.time_input('Pickup time (New York local time)', time(14,0))
    quote = st.number_input('Optional rideshare quote ($; 0 = no comparison)', min_value=0.0, value=0.0, step=1.0)
    submitted = st.form_submit_button('Estimate taxi fare', type='primary')
if submitted:
    try:
        fare = predict(model,pickup,dropoff,day,clock)
        st.metric('Estimated taxi fare', f'${fare:,.2f}')
        st.caption(f'{zones[pickup]} → {zones[dropoff]} | {day:%A, %B %d, %Y} at {clock:%I:%M %p}')
        if quote > 0:
            st.metric('Rideshare quote', f'${quote:,.2f}')
            st.write(f'Taxi estimate is ${abs(quote-fare):.2f} '+('lower' if fare<quote else 'higher' if fare>quote else 'different')+' than the quote.')
        if day.month not in (5,12):
            st.warning('This month is outside the May/December months described in the presentation; accuracy is not established.')
        st.caption('Estimate only; actual charges may differ. Tips, tolls and other charges are not separately estimated.')
    except Exception as e:
        st.error(f'Prediction unavailable: {e}')

st.divider()
st.subheader('Model insights')
st.write('The supplied model uses six features, including pickup month. The presentation reports the following results for its May + December experiment; these are reported metrics, not independently reproduced here.')
a,b,c=st.columns(3)
a.metric('MAE','$4.11'); b.metric('RMSE','$7.39'); c.metric('R²','0.812')
st.caption('MAE is an average absolute error, not a guaranteed error bound.')
scores=model.get_booster().get_score(importance_type='weight')
names={'PULocationID':'Pickup zone','DOLocationID':'Drop-off zone','pickup_hour':'Pickup hour','pickup_dayofweek':'Day of week','pickup_month':'Month','is_weekend':'Weekend'}
st.bar_chart(pd.DataFrame({'Feature':[names[k] for k in scores], 'Tree splits':list(scores.values())}).set_index('Feature'))
st.caption('Split frequency from the supplied model, not a per-trip explanation or causal effect.')
with st.expander('About the project and limitations'):
    st.write('The project compares regression models using NYC TLC yellow taxi records. XGBoost was selected for its strong performance. The presentation describes May 2026 and an expanded December 2025 experiment. Historical patterns may not reflect future fares, unusual routes, or changing fees.')
    st.markdown('[NYC TLC trip records and taxi zone lookup](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)')
