import streamlit as st
import pandas as pd
import sklearn 
import joblib as jb


## Data Frame Creation and steps to predicting
def Prediction(car_name, manf_year, car_age, car_fuel_type, car_transmission_type, ownership_lvl):
    ## Loading pickled items
    Encoder = jb.load('Encoder.h5')
    car_map = jb.load('car_name_mapper.h5')
    model = jb.load('model.h5')
    scaler = jb.load('Scaler.h5')
    
    ## Creating Data Frame
    df = pd.DataFrame(columns=['car_name', 'manufacture', 'Age','fuel_type', 'transmission', 'ownership'])
    df.loc[0, 'car_name'] = float(car_map[car_name])
    df.loc[0, 'manufacture'] = manf_year
    df.loc[0, 'Age'] = car_age
    df.loc[0, 'fuel_type'] = car_fuel_type
    df.loc[0, 'transmission'] = car_transmission_type
    df.loc[0, 'ownership'] = ownership_lvl
    df.loc[0, 'FuelEfficiency'] = 44.082822 ## Any number i will drop below columns anyway
    df.loc[0, 'Seats'] = 5
    df.loc[0, 'engine'] = 1956
    df.loc[0, 'kms_driven'] = 86226
    
    ## Scaling 
    scale_columns = ['kms_driven', 'manufacture', 'engine', 'Seats', 'Age', 'FuelEfficiency']
    df[scale_columns] = scaler.transform(df[scale_columns])
    df = df.iloc[:, :6]
    ## Encoding
    cols = ['fuel_type', 'transmission', 'ownership']
    encoded_cols = df[cols]
    desired_encoded_cols = pd.DataFrame(Encoder.transform(encoded_cols),
                 columns= Encoder.get_feature_names_out())[['fuel_type_Cng', 'fuel_type_Diesel', 'fuel_type_Lpg', 'transmission_Automatic', 'transmission_Manual', 'ownership_0th Owner', 'ownership_5th Owner']]
    df = pd.concat([df.drop(columns= cols), desired_encoded_cols], axis = 1)
    df['car_name'] = df['car_name'].astype(float)
    
    price = model.predict(df)[0]
    return price


## Setting up the page title and icon
st.set_page_config(
        page_icon = '🚗',
        page_title= 'Used Cars Price Prediction'
)

## header Centering
centered_style = """
    <style>
    .centered {
        display: flex;
        justify-content: center;
        align-items: center;
    }
    </style>
"""

centered_markdown = """
    <div class="centered">
        <h1 style="color:  GoldenRod;">Pick Your Desired Car Details 🚘</h1>
    </div>
"""

st.markdown(centered_style, unsafe_allow_html=True)
st.markdown(centered_markdown, unsafe_allow_html=True)







space, col2, space2 = st.columns([1,6,2])
with col2:
    # Taking Choice from user
    df = jb.load('dataframe.h5')
    
    ## Car Name
    car_name = st.selectbox(
        'Car Name',
         sorted(list(df.car_name.unique())))

    ## Fuel_type
    car_fuel_type = st.selectbox(
        'Car Fuel Type',
        sorted(list(df.fuel_type.unique())))

    ## Transmission Type
    car_transmission_type = st.selectbox(
        'Car Fuel Type',
        sorted(list(df.transmission.unique())))

    ## Ownership level
    ownership_lvl = st.selectbox(
        'Ownership Level',
        sorted(list(df.ownership.unique()))
    )

    ## MAnfacture Year
    manf_year = st.slider(
        'Car Manufacture Year',
        int(df.manufacture.min()), int(df.manufacture.max()), 1998, 1)
    st.write('You selected Year: ', manf_year)

    ## Car Age
    car_age = st.slider(
        'Car Age(Years)',
        int(df.Age.min()), int(df.Age.max()), 1, 1
    )
    st.write('Please Note That This Data Ends at 2022 so if the car in 2022 is Zero Age So Please Pick It Carefully')
    
    
    
# Prediction Button
st.markdown(
    """
<style>
button {
    height: auto;
    padding-top: 10px !important;
    padding-bottom: 10px !important;
    padding-left: 30px !important;
    padding-right: 30px !important;
}
</style>
""",
    unsafe_allow_html=True,
)

instructionCol, buttonCol = st.columns([0.8,2])
with buttonCol:
    if st.button('Predict Car Price'):
        price = Prediction(car_name, manf_year, car_age, car_fuel_type, car_transmission_type, ownership_lvl)
#         st.write(f'{price} Rupees')
        st.write(f"<span style='font-size: 20px;'>{price} Rupees</span>", unsafe_allow_html=True)
