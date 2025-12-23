# Farm Productivity Classification - FOML Hackathon 2024

## Overview
This project implements a **Machine Learning classifier** to predict farm productivity levels (low, medium, high) based on agricultural and environmental features. The model uses Random Forest classification to analyze various farm characteristics including irrigation systems, crop diversity, soil quality, and facility infrastructure.

## Project Structure
```
vnb-foml-2024-hackathon/
├── farm_productivity_classifier.py    # Main model implementation
├── descriptions.txt                    # Feature descriptions and data dictionary
├── README.md                           # This file
├── sample_submission.csv               # Sample submission format
├── train.csv                           # Training dataset
├── test.csv                            # Test dataset
```

## Key Features
- **Machine Learning Model**: Random Forest Classifier with Randomized Search Cross-Validation
- **Data Preprocessing**: Handling missing values, categorical encoding, and feature scaling
- **Performance Metrics**: F1-Score, Classification Report, and model evaluation
- **Multi-class Classification**: Classifies farm productivity into 3 levels (low, medium, high)

## Technologies Used
- **Python 3.x**
- **scikit-learn**: Machine learning framework
- **Pandas & NumPy**: Data manipulation and analysis
- **Random Forest**: Ensemble learning algorithm
- **StandardScaler & LabelEncoder**: Data preprocessing

## Dataset Features (70+ Agricultural Indicators)

### Farm Infrastructure
- **NumberGreenHouses**: Number of greenhouses on the farm
- **MainIrrigationSystemCount**: Count of main irrigation systems
- **PartialIrrigationSystemCount**: Count of partial irrigation systems
- **FarmVehicleCount**: Number of farm vehicles
- **FarmEquipmentArea**: Total area for all farm equipment
- **StorageAndFacilityCount**: Number of storage facilities
- **WaterReservoirCount**: Number of water reservoirs
- **TotalReservoirSize**: Total capacity of water reservoirs

### Agricultural Operations
- **CropSpeciesVariety**: Number of different crop species or varieties planted
- **PrimaryCropAreaSqft**: Area dedicated to the primary crop
- **TotalCultivatedAreaSqft**: Total cultivated area in square feet
- **NumberOfFarmingZones**: Number of distinct farming zones within the field
- **FarmClassification**: Small scale farm (1) or Medium scale farm (2)
- **TypeOfIrrigationSystem**: Drip (1), Trickle (4), Overhead (5), Surface (6), No irrigation (2), General (3)
- **HarvestProcessingType**: 12 different processing system types

### Soil & Water Quality
- **SoilFertilityType**: Low, medium, or high soil fertility
- **WaterAccessPoints**: Number of water access points (seasonal sources add 0.5)
- **HasPestControl**: Presence of pest control facility
- **FieldShadeCover**: Type of shade cover used on the field

### Property Characteristics
- **FieldSizeSqft**: Total size of the field in square feet
- **UndergroundStorageSqft**: Area of underground storage facilities
- **HarvestStorageSqft**: Area of harvest storage shed
- **FarmShedAreaSqft**: Area for farm shed/tool storage
- **FieldEstablishedYear**: Year the field was first cultivated

### Location & Administrative Data
- **Latitude & Longitude**: Geographic coordinates of field midpoint
- **NationalRegionCode**: Code for agricultural region
- **DistrictId**: District identification
- **TownId**: Town/city/village identification
- **FarmingCommunityId**: Neighborhood identification
- **AgriculturalPostalZone**: Postal zone of field location

### Financial Data
- **TaxLandValue**: Taxable land valuation
- **TaxAgrarianValue**: Taxable value of agrarian produce
- **TotalValue**: Total taxable valuation of land and produce
- **TotalTaxAssessed**: Total assessed tax in valuation year
- **ValuationYear**: Year of assessment
- **TaxOverdueStatus**: Indicates overdue taxes

### Field Configuration
- **CropFieldConfiguration**: Flat Field (3), Compact Rows (5), Hi-tech Farming (1), Traditional Rows (2), Vineyard Rows (4), Wide Fields (6)
- **FieldZoneLevel**: Ground level (1)
- **FieldConstructionType**: Frame (1), Masonry (2), Concrete (3), Metal (4)
- **AgricultureZoningCode**: Agriculture-specific zoning
- **OtherZoningCode**: Other land usage zoning

### Target Variable
- **Target**: Farm Productivity Level
  - **"low"**: Low productivity farm
  - **"medium"**: Medium productivity farm
  - **"high"**: High productivity farm

## Model Details
- **Algorithm**: Random Forest Classifier
- **Hyperparameter Tuning**: Randomized Search Cross-Validation
- **Feature Preprocessing**:
  - Numeric features: Mean imputation + Standard scaling
  - Categorical features: Most frequent value imputation + Label encoding
  - High missing value columns (>70%): Dropped before processing
- **Metrics**: F1-Score, Precision, Recall, Support

## How to Run

### Prerequisites
Install required dependencies:
```bash
pip install pandas numpy scikit-learn scipy
```

### Execution
```bash
# Basic usage
python farm_productivity_classifier.py

# With custom parameters (if applicable)
python farm_productivity_classifier.py --train train.csv --test test.csv
```

### Expected Output
The script will:
1. Load and preprocess training and test data
2. Handle missing values and encode categorical features
3. Train Random Forest classifier with optimized hyperparameters
4. Generate predictions on test set
5. Output classification metrics and performance evaluation
6. Generate submission file in the required format

## Results
The model evaluation results are saved in:
- `sample_submission.csv` - Predictions for the test dataset with UID and predicted target

## Features & Model Performance
The model achieves robust classification by considering:
- Farm infrastructure and equipment
- Agricultural practices and crop diversity
- Geographic and administrative factors
- Financial metrics and land value
- Water management and irrigation systems
- Processing capabilities and storage facilities

## Author
**Pavan Kumar Singarigalla**

## Hackathon Details
**Event**: FOML (Foundations of Machine Learning) Hackathon 2024
**VNB**: VNB Agriculture Analytics Challenge

## License
This project is created for educational and hackathon participation purposes.

## Notes
- Ensure train.csv and test.csv are in the same directory as the script
- The model handles both numeric and categorical features automatically
- Feature scaling and encoding are applied consistently to both train and test data
- Results are reproducible with fixed random states in preprocessing and model training
