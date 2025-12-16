"""
Poverty Rate Prediction Challenge Solution
Predicts household consumption and poverty rates from survey data
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')

# Poverty thresholds from the challenge description
POVERTY_THRESHOLDS = [3.17, 3.94, 4.60, 5.26, 5.88, 6.47, 7.06, 7.70, 8.40,
                      9.13, 9.87, 10.70, 11.62, 12.69, 14.03, 15.64, 17.76, 20.99, 27.37]

def calculate_threshold_weights(train_rates_df, reference_survey_id=300000):
    """
    Calculate threshold weights based on percentile ranks from reference survey.
    Formula: w_t = 1 - |0.4 - p_t| where p_t is the percentile rank of threshold t
    """
    # Get poverty rates for reference survey (300000)
    ref_rates = train_rates_df[train_rates_df['survey_id'] == reference_survey_id].iloc[0]
    
    weights = {}
    for threshold in POVERTY_THRESHOLDS:
        col_name = f'pct_hh_below_{threshold}'
        p_t = ref_rates[col_name]  # This is the percentile rank (poverty rate at this threshold)
        w_t = 1 - abs(0.4 - p_t)
        weights[threshold] = w_t
    
    return weights

def calculate_competition_metric(predicted_rates_df, actual_rates_df,
                                 predicted_consumption_df, actual_consumption_df,
                                 threshold_weights):
    """
    Calculate the competition metric: 90% poverty rate error + 10% consumption error
    
    Parameters:
    - predicted_rates_df: DataFrame with columns [survey_id, pct_hh_below_*]
    - actual_rates_df: DataFrame with columns [survey_id, pct_hh_below_*]
    - predicted_consumption_df: DataFrame with columns [survey_id, household_id, per_capita_household_consumption]
    - actual_consumption_df: DataFrame with columns [survey_id, hhid, cons_ppp17]
    - threshold_weights: Dict mapping threshold to weight
    """
    
    # Part 1: Poverty rate error (90% of metric)
    surveys = actual_rates_df['survey_id'].unique()
    S = len(surveys)
    
    poverty_rate_errors = []
    
    for survey_id in surveys:
        pred_survey = predicted_rates_df[predicted_rates_df['survey_id'] == survey_id].iloc[0]
        actual_survey = actual_rates_df[actual_rates_df['survey_id'] == survey_id].iloc[0]
        
        weighted_error_sum = 0
        weight_sum = 0
        
        for threshold in POVERTY_THRESHOLDS:
            col_name = f'pct_hh_below_{threshold}'
            
            r_pred = pred_survey[col_name]
            r_actual = actual_survey[col_name]
            w_t = threshold_weights[threshold]
            
            # Weighted absolute percentage error
            if r_actual > 0:
                error = abs(r_pred - r_actual) / r_actual
                weighted_error_sum += w_t * error
                weight_sum += w_t
        
        # Average weighted error for this survey
        if weight_sum > 0:
            survey_error = weighted_error_sum / weight_sum
            poverty_rate_errors.append(survey_error)
    
    # Average across all surveys
    poverty_rate_component = np.mean(poverty_rate_errors) if poverty_rate_errors else 0
    
    # Part 2: Household consumption error (10% of metric)
    # Merge predicted and actual consumption
    merged = predicted_consumption_df.merge(
        actual_consumption_df,
        left_on=['survey_id', 'household_id'],
        right_on=['survey_id', 'hhid'],
        how='inner'
    )
    
    # Calculate MAPE for consumption
    consumption_errors = []
    for _, row in merged.iterrows():
        c_pred = row['per_capita_household_consumption']
        c_actual = row['cons_ppp17']
        if c_actual > 0:
            error = abs(c_pred - c_actual) / c_actual
            consumption_errors.append(error)
    
    consumption_component = np.mean(consumption_errors) if consumption_errors else 0
    
    # Blended metric: 90% poverty rate + 10% consumption
    final_metric = 0.9 * poverty_rate_component + 0.1 * consumption_component
    
    return {
        'final_metric': final_metric,
        'poverty_rate_component': poverty_rate_component,
        'consumption_component': consumption_component,
        'poverty_rate_weight': 0.9,
        'consumption_weight': 0.1
    }

def load_data():
    """Load all training and test datasets"""
    print("Loading data...")
    train_features = pd.read_csv('train_hh_features.csv')
    train_gt = pd.read_csv('train_hh_gt.csv')
    train_rates = pd.read_csv('train_rates_gt.csv')
    test_features = pd.read_csv('test_hh_features.csv')
    
    # Merge training features with ground truth
    train_data = train_features.merge(train_gt, on=['hhid'], how='left')
    
    print(f"Training data shape: {train_data.shape}")
    print(f"Test data shape: {test_features.shape}")
    print(f"Training surveys: {train_data['survey_id_x'].unique()}")
    print(f"Test surveys: {test_features['survey_id'].unique()}")
    
    return train_data, test_features, train_rates

def preprocess_features(df, is_train=True):
    """Preprocess and engineer features"""
    df = df.copy()
    
    # Handle survey_id column name differences
    if 'survey_id_x' in df.columns:
        df['survey_id'] = df['survey_id_x']
        df = df.drop(['survey_id_x', 'survey_id_y'], axis=1, errors='ignore')
    
    # Identify categorical and numerical columns
    categorical_cols = []
    numerical_cols = []
    
    for col in df.columns:
        if col in ['hhid', 'survey_id', 'cons_ppp17', 'com']:
            continue
        if df[col].dtype == 'object':
            categorical_cols.append(col)
        else:
            numerical_cols.append(col)
    
    # One-hot encode categorical variables
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Create interaction features
    if 'hsize' in df_encoded.columns and 'utl_exp_ppp17' in df_encoded.columns:
        df_encoded['utl_per_capita'] = df_encoded['utl_exp_ppp17'] / (df_encoded['hsize'] + 1)
    
    if 'num_children5' in df_encoded.columns and 'num_children10' in df_encoded.columns and 'num_children18' in df_encoded.columns:
        df_encoded['total_children'] = df_encoded['num_children5'] + df_encoded['num_children10'] + df_encoded['num_children18']
    
    if 'num_adult_female' in df_encoded.columns and 'num_adult_male' in df_encoded.columns:
        df_encoded['total_adults'] = df_encoded['num_adult_female'] + df_encoded['num_adult_male']
    
    if 'sworkershh' in df_encoded.columns and 'hsize' in df_encoded.columns:
        df_encoded['workers_per_capita'] = df_encoded['sworkershh'] / (df_encoded['hsize'] + 1)
    
    # Count food consumption indicators
    consumed_cols = [col for col in df_encoded.columns if col.startswith('consumed')]
    if consumed_cols:
        # Convert Yes/No to 1/0 if they're still strings
        for col in consumed_cols:
            if df_encoded[col].dtype == 'object':
                df_encoded[col] = (df_encoded[col] == 'Yes').astype(int)
        df_encoded['food_diversity'] = df_encoded[consumed_cols].sum(axis=1)
    
    return df_encoded

def calculate_poverty_rates(predictions_df, survey_id, weights):
    """Calculate poverty rates at various thresholds using weighted population"""
    rates = {}
    
    # Get predictions and weights for this survey
    survey_data = predictions_df[predictions_df['survey_id'] == survey_id].copy()
    survey_weights = weights[weights.index.isin(survey_data.index)]
    
    # Calculate total population (sum of weights)
    total_population = survey_weights.sum()
    
    for threshold in POVERTY_THRESHOLDS:
        # Find households below threshold
        below_threshold = survey_data['per_capita_household_consumption'] < threshold
        
        # Calculate weighted count of people below threshold
        population_below = survey_weights[below_threshold].sum()
        
        # Calculate percentage
        rate = population_below / total_population if total_population > 0 else 0
        rates[f'pct_hh_below_{threshold}'] = rate
    
    return rates

def validate_on_training_data(train_data, train_rates, threshold_weights):
    """
    Perform cross-validation and calculate competition metric on training data
    """
    print("\n" + "="*60)
    print("VALIDATION ON TRAINING DATA")
    print("="*60)
    
    # Preprocess training data
    train_processed = preprocess_features(train_data, is_train=True)
    
    # Prepare features and target
    feature_cols = [col for col in train_processed.columns 
                   if col not in ['hhid', 'survey_id', 'cons_ppp17']]
    
    X = train_processed[feature_cols].fillna(train_processed[feature_cols].median())
    y = train_processed['cons_ppp17']
    
    # Use survey-based split for validation
    surveys = train_processed['survey_id'].unique()
    
    # Train on 2 surveys, validate on 1
    validation_results = []
    
    for val_survey in surveys:
        print(f"\nValidating on survey {val_survey}...")
        
        # Split data
        train_mask = train_processed['survey_id'] != val_survey
        val_mask = train_processed['survey_id'] == val_survey
        
        X_train_fold = X[train_mask]
        y_train_fold = y[train_mask]
        X_val_fold = X[val_mask]
        y_val_fold = y[val_mask]
        
        # Train model
        model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            min_samples_split=20,
            min_samples_leaf=10,
            subsample=0.8,
            random_state=42,
            verbose=0
        )
        model.fit(X_train_fold, y_train_fold)
        
        # Predict consumption
        val_predictions = model.predict(X_val_fold)
        val_predictions = np.maximum(val_predictions, 0.1)
        
        # Create predictions dataframe
        val_data = train_processed[val_mask].copy()
        val_data['predicted_consumption'] = val_predictions
        
        # Calculate predicted poverty rates
        predicted_rates = {}
        weights = val_data['weight']
        total_population = weights.sum()
        
        for threshold in POVERTY_THRESHOLDS:
            below_threshold = val_data['predicted_consumption'] < threshold
            population_below = weights[below_threshold].sum()
            rate = population_below / total_population if total_population > 0 else 0
            predicted_rates[f'pct_hh_below_{threshold}'] = rate
        
        predicted_rates['survey_id'] = val_survey
        
        # Get actual rates
        actual_rates = train_rates[train_rates['survey_id'] == val_survey]
        
        # Create dataframes for metric calculation
        pred_rates_df = pd.DataFrame([predicted_rates])
        
        pred_consumption_df = pd.DataFrame({
            'survey_id': val_data['survey_id'],
            'household_id': val_data['hhid'],
            'per_capita_household_consumption': val_predictions
        })
        
        actual_consumption_df = val_data[['survey_id', 'hhid', 'cons_ppp17']].copy()
        
        # Calculate competition metric
        metric_result = calculate_competition_metric(
            pred_rates_df, actual_rates,
            pred_consumption_df, actual_consumption_df,
            threshold_weights
        )
        
        validation_results.append({
            'survey_id': val_survey,
            **metric_result
        })
        
        print(f"  Final Metric: {metric_result['final_metric']:.4f}")
        print(f"  Poverty Rate Component (90%): {metric_result['poverty_rate_component']:.4f}")
        print(f"  Consumption Component (10%): {metric_result['consumption_component']:.4f}")
    
    # Average across all validation folds
    avg_metric = np.mean([r['final_metric'] for r in validation_results])
    avg_poverty = np.mean([r['poverty_rate_component'] for r in validation_results])
    avg_consumption = np.mean([r['consumption_component'] for r in validation_results])
    
    print("\n" + "="*60)
    print("AVERAGE VALIDATION RESULTS")
    print("="*60)
    print(f"Average Final Metric: {avg_metric:.4f}")
    print(f"Average Poverty Rate Component: {avg_poverty:.4f}")
    print(f"Average Consumption Component: {avg_consumption:.4f}")
    print("="*60)
    
    return validation_results

def train_model(X_train, y_train):
    """Train gradient boosting model for consumption prediction"""
    print("\nTraining Gradient Boosting model...")
    
    # Use Gradient Boosting with optimized parameters
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        min_samples_split=20,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=42,
        verbose=0
    )
    
    # Train model
    model.fit(X_train, y_train)
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, 
                                cv=5, scoring='neg_mean_absolute_percentage_error')
    print(f"CV MAPE: {-cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    return model

def main():
    """Main execution function"""
    print("="*60)
    print("Poverty Rate Prediction Challenge")
    print("="*60)
    
    # Load data
    train_data, test_features, train_rates = load_data()
    
    # Calculate threshold weights based on reference survey (300000)
    print("\nCalculating threshold weights...")
    threshold_weights = calculate_threshold_weights(train_rates, reference_survey_id=300000)
    print("Threshold weights:")
    for threshold, weight in threshold_weights.items():
        print(f"  ${threshold}: {weight:.4f}")
    
    # Perform validation on training data
    validation_results = validate_on_training_data(train_data, train_rates, threshold_weights)
    
    # Preprocess training data
    print("\nPreprocessing training data...")
    train_processed = preprocess_features(train_data, is_train=True)
    
    # Prepare features and target
    feature_cols = [col for col in train_processed.columns
                   if col not in ['hhid', 'survey_id', 'cons_ppp17']]
    
    X_train = train_processed[feature_cols]
    y_train = train_processed['cons_ppp17']
    train_weights = train_processed['weight']
    
    print(f"\nNumber of features: {len(feature_cols)}")
    print(f"Training samples: {len(X_train)}")
    
    # Handle missing values
    X_train = X_train.fillna(X_train.median())
    
    # Train model on full training data
    model = train_model(X_train, y_train)
    
    # Preprocess test data
    print("\nPreprocessing test data...")
    test_processed = preprocess_features(test_features, is_train=False)
    
    # Align test features with training features
    missing_cols = set(feature_cols) - set(test_processed.columns)
    for col in missing_cols:
        test_processed[col] = 0
    
    X_test = test_processed[feature_cols]
    X_test = X_test.fillna(X_train.median())
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = model.predict(X_test)
    
    # Ensure predictions are positive
    predictions = np.maximum(predictions, 0.1)
    
    # Create household consumption predictions dataframe
    household_predictions = pd.DataFrame({
        'survey_id': test_processed['survey_id'],
        'household_id': test_processed['hhid'],
        'per_capita_household_consumption': predictions
    })
    
    print(f"\nPrediction statistics:")
    print(household_predictions['per_capita_household_consumption'].describe())
    
    # Calculate poverty rates for each test survey
    print("\nCalculating poverty rates...")
    poverty_rates = []
    
    for survey_id in test_processed['survey_id'].unique():
        print(f"Processing survey {survey_id}...")
        rates = calculate_poverty_rates(
            household_predictions, 
            survey_id,
            test_processed.loc[test_processed['survey_id'] == survey_id, 'weight']
        )
        rates['survey_id'] = survey_id
        poverty_rates.append(rates)
    
    poverty_df = pd.DataFrame(poverty_rates)
    
    # Reorder columns to match submission format
    cols = ['survey_id'] + [f'pct_hh_below_{t}' for t in POVERTY_THRESHOLDS]
    poverty_df = poverty_df[cols]
    
    print("\nPoverty rate predictions:")
    print(poverty_df)
    
    # Save predictions
    print("\nSaving predictions...")
    household_predictions.to_csv('predicted_household_consumption.csv', index=False)
    poverty_df.to_csv('predicted_poverty_distribution.csv', index=False)
    
    print("\n" + "="*60)
    print("Predictions saved successfully!")
    print("Files created:")
    print("  - predicted_household_consumption.csv")
    print("  - predicted_poverty_distribution.csv")
    print("="*60)
    
    return household_predictions, poverty_df

if __name__ == "__main__":
    household_preds, poverty_preds = main()

# Made with Bob
