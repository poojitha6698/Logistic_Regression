import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


def show_eda(df):

    st.header("Exploratory Data Analysis")

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")
    fig1, ax1 = plt.subplots(figsize=(12,8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax1)
    st.pyplot(fig1)

    # Target Distribution
    st.subheader("Target Variable Distribution")
    fig2, ax2 = plt.subplots()
    sns.countplot(x='deposit', data=df, ax=ax2)
    st.pyplot(fig2)

    # Age Distribution
    st.subheader("Age Distribution")
    fig3, ax3 = plt.subplots()
    sns.histplot(df['age'], kde=True, ax=ax3)
    st.pyplot(fig3)

    # Balance Distribution
    st.subheader("Balance Distribution")
    fig4, ax4 = plt.subplots()
    sns.histplot(df['balance'], kde=True, ax=ax4)
    st.pyplot(fig4)

    # Boxplot
    st.subheader("Age vs Deposit")
    fig5, ax5 = plt.subplots()
    sns.boxplot(x='deposit', y='age', data=df, ax=ax5)
    st.pyplot(fig5)