import streamlit as st
import pandas as pd
from health_optimizer import HealthRecordOptimizer
import os

st.set_page_config(page_title="Health Record Optimizer", page_icon="🏥", layout="wide")

st.title("🏥 AI-Powered Health Record Optimizer")
st.markdown("### No coding required! Upload your patient data and get automated analysis.")

# File upload section
st.header("📁 Step 1: Upload Your Data")
uploaded_file = st.file_uploader("Upload patient data (CSV or Excel)", type=['csv', 'xlsx'])

if uploaded_file is not None:
    # Save the uploaded file
    file_extension = uploaded_file.name.split('.')[-1]
    temp_file = f"uploaded_data.{file_extension}"
    
    with open(temp_file, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.success("✅ File uploaded successfully!")
    
    # Load and preview data
    if file_extension == 'csv':
        df = pd.read_csv(temp_file)
    else:
        df = pd.read_excel(temp_file)
    
    st.subheader("📊 Data Preview")
    st.write(f"Found {len(df)} records with {len(df.columns)} columns")
    st.dataframe(df.head())
    
    # Analysis options
    st.header("⚙️ Step 2: Choose Analysis Options")
    
    col1, col2 = st.columns(2)
    with col1:
        run_validation = st.checkbox("Data Quality Check", value=True)
        run_cleaning = st.checkbox("Auto-Clean Data", value=True)
        run_anomaly = st.checkbox("Find Anomalies", value=True)
    
    with col2:
        generate_insights = st.checkbox("Medical Insights", value=True)
        create_charts = st.checkbox("Create Charts", value=True)
        save_results = st.checkbox("Save Results", value=True)
    
    # Run analysis button
    st.header("🚀 Step 3: Run Analysis")
    if st.button("Start Analysis", type="primary", use_container_width=True):
        with st.spinner("Analyzing your health records... This may take a few moments."):
            
            # Initialize the optimizer
            optimizer = HealthRecordOptimizer()
            optimizer.patient_data = df
            
            results = []
            
            # Run selected analyses
            if run_validation:
                with st.expander("📋 Data Validation Results"):
                    validation = optimizer.validate_data_quality()
                    st.json(validation)
                    results.append("✅ Data validation completed")
            
            if run_cleaning:
                with st.expander("🧹 Data Cleaning Log"):
                    cleaned = optimizer.clean_data()
                    st.success(f"Cleaned {len(cleaned)} records")
                    for log in optimizer.cleaning_log:
                        st.write(f"• {log}")
                    results.append("✅ Data cleaning completed")
            
            if run_anomaly:
                with st.expander("🔍 Anomaly Detection"):
                    anomalies = optimizer.detect_anomalies()
                    st.warning(f"Found {len(anomalies)} unusual records")
                    if not anomalies.empty:
                        st.dataframe(anomalies[['patient_id', 'age', 'anomaly_score']].head(10))
                    results.append("✅ Anomaly detection completed")
            
            if generate_insights:
                with st.expander("💡 Medical Insights"):
                    insights = optimizer.generate_medical_insights()
                    results.append("✅ Medical insights generated")
            
            if create_charts:
                with st.expander("📈 Visualizations"):
                    optimizer.create_visualizations()
                    st.image('health_record_analysis.png')
                    results.append("✅ Charts created")
            
            # Generate final report
            with st.expander("📄 Summary Report"):
                report = optimizer.generate_comprehensive_report()
                results.append("✅ Final report generated")
            
            # Show completion message
            st.balloons()
            st.success("Analysis Complete!")
            
            # Download section
            st.header("📥 Step 4: Download Results")
            
            if save_results:
                # Save cleaned data
                output_file = "cleaned_patient_data.csv"
                optimizer.patient_data.to_csv(output_file, index=False)
                
                # Create download buttons
                col1, col2 = st.columns(2)
                
                with col1:
                    with open(output_file, "rb") as file:
                        st.download_button(
                            label="📥 Download Cleaned Data (CSV)",
                            data=file,
                            file_name="cleaned_patient_data.csv",
                            mime="text/csv"
                        )
                
                with col2:
                    with open('health_record_analysis.png', "rb") as file:
                        st.download_button(
                            label="📥 Download Charts (PNG)",
                            data=file,
                            file_name="health_analysis_charts.png",
                            mime="image/png"
                        )

else:
    # Show instructions when no file is uploaded
    st.info("👆 Please upload your patient data file to begin")
    
    st.header("📋 Expected Data Format")
    st.markdown("""
    Your file should include columns like:
    - **patient_id**: Unique identifier (PAT001, PAT002, etc.)
    - **age**: Patient age in years
    - **gender**: M, F, or Other
    - **blood_pressure**: Format like "120/80"
    - **heart_rate**: Beats per minute
    - **temperature**: Body temperature in Celsius
    - **blood_sugar**: mg/dL
    - **cholesterol**: mg/dL
    - **weight**: kg
    - **height**: cm
    
    ### Example Data:
    """)
    
    sample_data = pd.DataFrame({
        'patient_id': ['PAT001', 'PAT002', 'PAT003'],
        'age': [45, 32, 67],
        'gender': ['M', 'F', 'M'],
        'blood_pressure': ['120/80', '110/70', '140/90'],
        'heart_rate': [72, 68, 85],
        'temperature': [36.6, 37.1, 36.8],
        'blood_sugar': [95, 102, 145],
        'cholesterol': [180, 195, 240],
        'weight': [75.5, 62.3, 88.1],
        'height': [175.0, 165.0, 172.0]
    })
    st.dataframe(sample_data)

# Footer
st.markdown("---")
st.markdown("*Built with Python for healthcare data analysis*")