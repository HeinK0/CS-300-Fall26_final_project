import pickle

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hein Ko CS 300-Fall26 Final Project", page_icon="💳")
st.title("Credit card customer clusters")
st.sidebar.image("Secondary Logo_vertical-01.png")
st.sidebar.markdown("Name - Hein Ko Ko Oo")
st.sidebar.markdown("Student ID - PIUS20240075")
st.sidebar.markdown("Class - CS300-Fall 26")
st.write("Which customers use their cards in similar ways? Try a profile to find its closest K-Means group.")

# 1. Load the two objects saved by the notebook.
with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

with open("kmeans.pkl", "rb") as file:
    kmeans = pickle.load(file)

# 2. Calculate each group's averages in the original units.
customers = pd.read_csv("customers.csv")
features = customers.columns.tolist()
customers["Cluster"] = kmeans.labels_
averages = customers.groupby("Cluster")[features].mean()
counts = customers["Cluster"].value_counts()

profile, groups, method = st.tabs(["Try a customer", "Compare groups", "Why two groups?"])

with profile:
    # 3. Collect the five values in the same order used in training.
    st.caption("Use sample values. The transaction amount and count cover the last 12 months.")
    with st.form("customer"):
        left, right = st.columns(2)
        with left:
            limit = st.number_input("Credit limit", 1438.3, 34516.0, 5000.0, step=100.0)
            utilization = st.number_input("Average utilization (%)", 0.0, 99.9, 20.0, step=0.1)
            age = st.number_input("Customer age (years)", 26, 73, 46)
        with right:
            amount = st.number_input("Total transaction amount", 510, 18484, 3500, step=100)
            count = st.number_input("Number of transactions", 10, 139, 60)
        submitted = st.form_submit_button("Find my cluster", type="primary")

    if submitted:
        # 4. Convert 20% to 0.20, scale the row and find the nearest center.
        customer = pd.DataFrame(
            [[limit, utilization / 100, amount, count, age]], columns=features
        )
        scaled_customer = scaler.transform(customer)
        cluster = kmeans.predict(scaled_customer)[0]

        if cluster == averages["Total_Trans_Amt"].idxmax():
            name = "Higher annual spending"
        else:
            name = "Lower annual spending"

        st.success(f"Cluster {cluster} · {name}")
        group = averages.loc[cluster]
        st.write(f"The {counts[cluster]:,} customers in this group averaged "
                 f"{group['Total_Trans_Ct']:.0f} transactions and "
                 f"{group['Total_Trans_Amt']:,.0f} in spending over 12 months.")
        st.caption("K-Means compares all five values. The group name describes an average.")
    else:
        st.info("Try the default values first. Then change the amount to 14,000 and the count to 110.")

with groups:
    st.subheader("Card use across 10,127 customers")
    st.caption("Each point is one customer. This chart shows two of the five features.")
    st.write("**Average values by cluster**")
    table = averages.T.copy()
    table.loc["Avg_Utilization_Ratio"] = table.loc["Avg_Utilization_Ratio"] * 100
    table.index = ["Credit limit", "Utilization (%)", "Annual amount", "Transactions", "Age (years)"]
    table.columns = [f"Cluster 0 ({counts[0]:,})", f"Cluster 1 ({counts[1]:,})"]
    st.table(table.round(2))
    st.write("The higher-spending group makes more transactions but uses a smaller share of its credit limit.")

with method:
    st.subheader("Choosing the number of clusters")
    st.write("1. Standardize the five columns so large numbers do not dominate the distances.")
    st.write("2. Fit K-Means with 2 to 7 groups. Compare how close each customer is to its own group and the nearest other group.")
    st.write("3. Choose two groups. They gave the highest silhouette score (0.347). The groups still overlap.")
    st.caption("The notebook also shows the elbow method. Its curve bends near three groups.")
    st.markdown("Source · [Credit Card customers by Sakshi Goyal](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)")
