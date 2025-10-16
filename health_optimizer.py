import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import re
from faker import Faker
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class HealthRecordOptimizer:
    def __init__(self):
        self.patient_data = None
        self.validation_report = {}
        self.cleaning_log = []
        
    def generate_sample_data(self, num_records=1000):
        """Generate synthetic patient records for testing"""
        print("Generating sample patient records...")
        fake = Faker()
        
        records = []
        for i in range(num_records):
            record = {
                'patient_id': f"PAT{str(i).zfill(6)}",
                'first_name': fake.first_name(),
                'last_name': fake.last_name(),
                'age': np.random.randint(1, 100),
                'gender': np.random.choice(['M', 'F', 'Other'], p=[0.48, 0.48, 0.04]),
                'blood_pressure': f"{np.random.randint(90, 180)}/{np.random.randint(60, 120)}",
                'heart_rate': np.random.randint(40, 120),
                'temperature': round(np.random.uniform(36.0, 39.5), 1),
                'blood_sugar': np.random.randint(70, 300),
                'cholesterol': np.random.randint(150, 300),
                'weight': round(np.random.uniform(45, 150), 1),
                'height': round(np.random.uniform(150, 200), 1),
                'visit_date': fake.date_between(start_date='-2y', end_date='today'),
                'diagnosis_code': np.random.choice(['I10', 'E11', 'J45', 'M54', 'F41'], 
                                                 p=[0.2, 0.15, 0.15, 0.3, 0.2]),
                'medication': np.random.choice(['Metformin', 'Lisinopril', 'Albuterol', 
                                              'Ibuprofen', 'Sertraline', 'None']),
                'insurance_id': f"INS{np.random.randint(100000, 999999)}",
                'emergency_contact': fake.phone_number()
            }
            records.append(record)
        
        self.patient_data = pd.DataFrame(records)
        print(f"Generated {len(self.patient_data)} sample patient records")
        return self.patient_data
    
    def validate_data_quality(self):
        """Comprehensive data validation checks"""
        print("\n=== DATA VALIDATION ===")
        validation_results = {}
        
        # 1. Check for missing values
        missing_data = self.patient_data.isnull().sum()
        validation_results['missing_values'] = missing_data[missing_data > 0].to_dict()
        
        # 2. Validate data types
        expected_types = {
            'age': 'int64',
            'heart_rate': 'int64',
            'temperature': 'float64',
            'blood_sugar': 'int64',
            'cholesterol': 'int64',
            'weight': 'float64',
            'height': 'float64'
        }
        
        type_issues = {}
        for col, expected_type in expected_types.items():
            if col in self.patient_data.columns:
                actual_type = str(self.patient_data[col].dtype)
                if actual_type != expected_type:
                    type_issues[col] = f"Expected {expected_type}, got {actual_type}"
        
        validation_results['data_type_issues'] = type_issues
        
        # 3. Range validation
        range_checks = {
            'age': (0, 120),
            'heart_rate': (30, 200),
            'temperature': (35.0, 42.0),
            'blood_sugar': (50, 500),
            'cholesterol': (100, 400),
            'weight': (30, 200),
            'height': (100, 220)
        }
        
        range_violations = {}
        for field, (min_val, max_val) in range_checks.items():
            if field in self.patient_data.columns:
                out_of_range = self.patient_data[
                    (self.patient_data[field] < min_val) | 
                    (self.patient_data[field] > max_val)
                ]
                if len(out_of_range) > 0:
                    range_violations[field] = len(out_of_range)
        
        validation_results['range_violations'] = range_violations
        
        # 4. Format validation
        format_issues = {}
        
        # Blood pressure format (XXX/XXX)
        bp_pattern = r'^\d{2,3}/\d{2,3}$'
        invalid_bp = self.patient_data[~self.patient_data['blood_pressure'].astype(str).str.match(bp_pattern)]
        if len(invalid_bp) > 0:
            format_issues['blood_pressure'] = len(invalid_bp)
        
        # Patient ID format
        id_pattern = r'^PAT\d{6}$'
        invalid_ids = self.patient_data[~self.patient_data['patient_id'].str.match(id_pattern)]
        if len(invalid_ids) > 0:
            format_issues['patient_id'] = len(invalid_ids)
        
        validation_results['format_issues'] = format_issues
        
        # 5. Consistency checks
        consistency_issues = {}
        
        # BMI calculation consistency
        self.patient_data['bmi'] = self.patient_data['weight'] / ((self.patient_data['height']/100) ** 2)
        extreme_bmi = self.patient_data[(self.patient_data['bmi'] < 15) | (self.patient_data['bmi'] > 50)]
        if len(extreme_bmi) > 0:
            consistency_issues['extreme_bmi'] = len(extreme_bmi)
        
        validation_results['consistency_issues'] = consistency_issues
        
        self.validation_report = validation_results
        return validation_results
    
    def clean_data(self):
        """Automated data cleaning based on validation results"""
        print("\n=== DATA CLEANING ===")
        original_count = len(self.patient_data)
        
        # Remove duplicates
        self.patient_data = self.patient_data.drop_duplicates(subset=['patient_id'])
        self.cleaning_log.append(f"Removed {original_count - len(self.patient_data)} duplicate records")
        
        # Fix data type issues
        numeric_columns = ['age', 'heart_rate', 'temperature', 'blood_sugar', 'cholesterol', 'weight', 'height']
        for col in numeric_columns:
            if col in self.patient_data.columns:
                self.patient_data[col] = pd.to_numeric(self.patient_data[col], errors='coerce')
        
        # Handle range violations by capping extreme values
        range_limits = {
            'age': (0, 120),
            'heart_rate': (30, 200),
            'temperature': (35.0, 42.0),
            'blood_sugar': (50, 500),
            'cholesterol': (100, 400),
            'weight': (30, 200),
            'height': (100, 220)
        }
        
        for field, (min_val, max_val) in range_limits.items():
            if field in self.patient_data.columns:
                before = len(self.patient_data[self.patient_data[field] < min_val]) + len(self.patient_data[self.patient_data[field] > max_val])
                self.patient_data[field] = self.patient_data[field].clip(lower=min_val, upper=max_val)
                after = len(self.patient_data[self.patient_data[field] < min_val]) + len(self.patient_data[self.patient_data[field] > max_val])
                if before > after:
                    self.cleaning_log.append(f"Capped {before - after} {field} values to valid range")
        
        # Fill missing values with appropriate strategies
        for column in self.patient_data.select_dtypes(include=[np.number]).columns:
            if self.patient_data[column].isnull().sum() > 0:
                median_val = self.patient_data[column].median()
                self.patient_data[column].fillna(median_val, inplace=True)
                self.cleaning_log.append(f"Filled missing {column} with median value: {median_val}")
        
        for column in self.patient_data.select_dtypes(include=['object']).columns:
            if self.patient_data[column].isnull().sum() > 0:
                self.patient_data[column].fillna('Unknown', inplace=True)
                self.cleaning_log.append(f"Filled missing {column} with 'Unknown'")
        
        print("Data cleaning completed!")
        for log_entry in self.cleaning_log:
            print(f"  - {log_entry}")
        
        return self.patient_data
    
    def detect_anomalies(self):
        """Use machine learning to detect anomalous patient records"""
        print("\n=== ANOMALY DETECTION ===")
        
        # Select numerical features for anomaly detection
        features = ['age', 'heart_rate', 'temperature', 'blood_sugar', 'cholesterol', 'weight', 'height']
        feature_data = self.patient_data[features].copy()
        
        # Handle any remaining missing values
        feature_data = feature_data.fillna(feature_data.median())
        
        # Standardize features
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(feature_data)
        
        # Train Isolation Forest
        iso_forest = IsolationForest(contamination=0.05, random_state=42)
        anomalies = iso_forest.fit_predict(scaled_features)
        
        # Add anomaly scores to dataframe
        self.patient_data['anomaly_score'] = iso_forest.decision_function(scaled_features)
        self.patient_data['is_anomaly'] = anomalies == -1
        
        anomaly_count = self.patient_data['is_anomaly'].sum()
        print(f"Detected {anomaly_count} anomalous records ({anomaly_count/len(self.patient_data)*100:.1f}%)")
        
        return self.patient_data[self.patient_data['is_anomaly']]
    
    def generate_medical_insights(self):
        """Generate automated medical insights and risk assessments"""
        print("\n=== MEDICAL INSIGHTS ===")
        
        insights = []
        
        # BMI Classification
        self.patient_data['bmi_category'] = pd.cut(self.patient_data['bmi'], 
                                                  bins=[0, 18.5, 25, 30, 35, 40, 100],
                                                  labels=['Underweight', 'Normal', 'Overweight', 
                                                         'Obese I', 'Obese II', 'Obese III'])
        
        bmi_dist = self.patient_data['bmi_category'].value_counts()
        insights.append("BMI Distribution:")
        for category, count in bmi_dist.items():
            insights.append(f"  - {category}: {count} patients ({count/len(self.patient_data)*100:.1f}%)")
        
        # Hypertension risk based on blood pressure
        def extract_systolic(bp):
            try:
                return int(bp.split('/')[0])
            except:
                return 120
        
        self.patient_data['systolic_bp'] = self.patient_data['blood_pressure'].apply(extract_systolic)
        hypertensive = self.patient_data[self.patient_data['systolic_bp'] >= 140]
        insights.append(f"\nHypertension Risk: {len(hypertensive)} patients with systolic BP ≥ 140")
        
        # Diabetes risk based on blood sugar
        diabetic_risk = self.patient_data[self.patient_data['blood_sugar'] > 126]
        insights.append(f"Diabetes Risk: {len(diabetic_risk)} patients with blood sugar > 126 mg/dL")
        
        # High cholesterol risk
        high_chol = self.patient_data[self.patient_data['cholesterol'] > 240]
        insights.append(f"High Cholesterol Risk: {len(high_chol)} patients with cholesterol > 240 mg/dL")
        
        # Print insights
        for insight in insights:
            print(insight)
        
        return insights
    
    def create_visualizations(self):
        """Generate comprehensive visualizations"""
        print("\n=== GENERATING VISUALIZATIONS ===")
        
        plt.figure(figsize=(15, 12))
        
        # 1. Age distribution
        plt.subplot(2, 3, 1)
        plt.hist(self.patient_data['age'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Age Distribution')
        plt.xlabel('Age')
        plt.ylabel('Frequency')
        
        # 2. BMI distribution
        plt.subplot(2, 3, 2)
        plt.hist(self.patient_data['bmi'], bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
        plt.title('BMI Distribution')
        plt.xlabel('BMI')
        plt.ylabel('Frequency')
        
        # 3. Blood sugar vs Cholesterol
        plt.subplot(2, 3, 3)
        plt.scatter(self.patient_data['blood_sugar'], self.patient_data['cholesterol'], 
                   alpha=0.6, c=self.patient_data['age'], cmap='viridis')
        plt.colorbar(label='Age')
        plt.title('Blood Sugar vs Cholesterol')
        plt.xlabel('Blood Sugar (mg/dL)')
        plt.ylabel('Cholesterol (mg/dL)')
        
        # 4. Heart rate distribution
        plt.subplot(2, 3, 4)
        plt.boxplot(self.patient_data['heart_rate'])
        plt.title('Heart Rate Distribution')
        plt.ylabel('Beats per Minute')
        
        # 5. Anomaly scores
        plt.subplot(2, 3, 5)
        plt.hist(self.patient_data['anomaly_score'], bins=20, alpha=0.7, color='salmon', edgecolor='black')
        plt.title('Anomaly Score Distribution')
        plt.xlabel('Anomaly Score')
        plt.ylabel('Frequency')
        
        # 6. Gender distribution
        plt.subplot(2, 3, 6)
        gender_counts = self.patient_data['gender'].value_counts()
        plt.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%')
        plt.title('Gender Distribution')
        
        plt.tight_layout()
        plt.savefig('health_record_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualizations saved as 'health_record_analysis.png'")
    
    def generate_comprehensive_report(self):
        """Generate a comprehensive validation and optimization report"""
        print("\n" + "="*50)
        print("COMPREHENSIVE HEALTH RECORD OPTIMIZATION REPORT")
        print("="*50)
        
        report = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'total_records': len(self.patient_data),
            'data_quality_metrics': {},
            'medical_insights': {},
            'anomalies_detected': {},
            'cleaning_operations': self.cleaning_log
        }
        
        # Data Quality Metrics
        report['data_quality_metrics'] = {
            'missing_values': len(self.patient_data) - len(self.patient_data.dropna()),
            'duplicate_records': len(self.patient_data) - len(self.patient_data.drop_duplicates(subset=['patient_id'])),
            'data_completeness': (1 - (self.patient_data.isnull().sum().sum() / (len(self.patient_data) * len(self.patient_data.columns)))) * 100
        }
        
        # Medical Insights Summary
        normal_bp = len(self.patient_data[self.patient_data['systolic_bp'] < 120])
        elevated_bp = len(self.patient_data[(self.patient_data['systolic_bp'] >= 120) & (self.patient_data['systolic_bp'] < 140)])
        high_bp = len(self.patient_data[self.patient_data['systolic_bp'] >= 140])
        
        report['medical_insights'] = {
            'average_age': self.patient_data['age'].mean(),
            'average_bmi': self.patient_data['bmi'].mean(),
            'blood_pressure_categories': {
                'Normal': normal_bp,
                'Elevated': elevated_bp,
                'High': high_bp
            },
            'diabetes_risk_patients': len(self.patient_data[self.patient_data['blood_sugar'] > 126]),
            'high_cholesterol_patients': len(self.patient_data[self.patient_data['cholesterol'] > 240])
        }
        
        # Anomalies
        report['anomalies_detected'] = {
            'total_anomalies': self.patient_data['is_anomaly'].sum(),
            'anomaly_rate': (self.patient_data['is_anomaly'].sum() / len(self.patient_data)) * 100
        }
        
        # Print Report
        print(f"\n1. DATA QUALITY SUMMARY:")
        print(f"   - Total Records: {report['total_records']}")
        print(f"   - Data Completeness: {report['data_quality_metrics']['data_completeness']:.1f}%")
        print(f"   - Missing Values: {report['data_quality_metrics']['missing_values']}")
        
        print(f"\n2. MEDICAL INSIGHTS:")
        print(f"   - Average Age: {report['medical_insights']['average_age']:.1f} years")
        print(f"   - Average BMI: {report['medical_insights']['average_bmi']:.1f}")
        print(f"   - Blood Pressure Distribution:")
        for category, count in report['medical_insights']['blood_pressure_categories'].items():
            percentage = (count / report['total_records']) * 100
            print(f"     * {category}: {count} patients ({percentage:.1f}%)")
        
        print(f"\n3. RISK ASSESSMENT:")
        print(f"   - Diabetes Risk Patients: {report['medical_insights']['diabetes_risk_patients']}")
        print(f"   - High Cholesterol Patients: {report['medical_insights']['high_cholesterol_patients']}")
        
        print(f"\n4. ANOMALY DETECTION:")
        print(f"   - Total Anomalies: {report['anomalies_detected']['total_anomalies']}")
        print(f"   - Anomaly Rate: {report['anomalies_detected']['anomaly_rate']:.1f}%")
        
        print(f"\n5. DATA CLEANING OPERATIONS:")
        for operation in report['cleaning_operations']:
            print(f"   - {operation}")
        
        return report

# Example usage and demonstration
def main():
    """Main function to demonstrate the health record optimization workflow"""
    
    # Initialize the optimizer
    optimizer = HealthRecordOptimizer()
    
    # Generate sample data
    sample_data = optimizer.generate_sample_data(1000)
    
    # Introduce some data quality issues for demonstration
    sample_data.loc[10:15, 'age'] = 150  # Invalid ages
    sample_data.loc[20:25, 'blood_pressure'] = 'invalid'  # Invalid format
    sample_data.loc[30:35, 'heart_rate'] = None  # Missing values
    
    # Run the complete optimization workflow
    print("\n" + "="*60)
    print("AI-POWERED HEALTH RECORD OPTIMIZATION WORKFLOW")
    print("="*60)
    
    # Step 1: Data Validation
    validation_results = optimizer.validate_data_quality()
    
    # Step 2: Data Cleaning
    cleaned_data = optimizer.clean_data()
    
    # Step 3: Anomaly Detection
    anomalies = optimizer.detect_anomalies()
    
    # Step 4: Medical Insights
    insights = optimizer.generate_medical_insights()
    
    # Step 5: Visualizations
    optimizer.create_visualizations()
    
    # Step 6: Comprehensive Report
    final_report = optimizer.generate_comprehensive_report()
    
    # Save cleaned data
    cleaned_data.to_csv('optimized_health_records.csv', index=False)
    print(f"\nOptimized health records saved to 'optimized_health_records.csv'")
    
    return optimizer, final_report

if __name__ == "__main__":
    # Install required packages if not already installed
    try:
        import faker
        import sklearn
    except ImportError:
        print("Please install required packages: pip install faker scikit-learn pandas numpy matplotlib seaborn")
    
    # Run the main workflow
    optimizer, report = main()