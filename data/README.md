# Data Directory

This directory contains datasets for training and evaluating the recommendation system.

## Directory Structure

```
data/
├── raw/                    # Original, immutable data
│   ├── users.csv
│   ├── products.csv
│   └── interactions.csv
│
├── processed/              # Cleaned and processed data
│   ├── user_embeddings.npy
│   ├── product_embeddings.npy
│   └── interaction_matrix.npz
│
├── sample/                 # Sample datasets for testing
│   ├── sample_users.csv
│   ├── sample_products.csv
│   └── sample_interactions.csv
│
└── external/               # Data from external sources
    └── README.md
```

## Data Format

### Users Data (users.csv)

```csv
user_id,name,age,location,signup_date
0,User_0,25,New York,2023-01-15
1,User_1,30,Los Angeles,2023-02-20
...
```

### Products Data (products.csv)

```csv
product_id,name,description,category,price
0,Product_0,Description of product 0,Electronics,99.99
1,Product_1,Description of product 1,Books,19.99
...
```

### Interactions Data (interactions.csv)

```csv
user_id,product_id,interaction_type,rating,timestamp
0,5,purchase,5,2023-03-15 10:30:00
0,10,view,0,2023-03-15 11:00:00
1,3,purchase,4,2023-03-16 14:20:00
...
```

**Interaction Types:**
- `view`: User viewed the product
- `click`: User clicked on the product
- `cart`: User added to cart
- `purchase`: User purchased the product

**Rating:** 
- 0 for view/click
- 1-5 for purchases (if available)

## Embeddings Format

### User Embeddings (user_embeddings.npy)

NumPy array of shape `(N_users, embedding_dim)`
- Each row represents one user
- Values are floating point numbers
- Typically normalized (L2 norm = 1)

### Product Embeddings (product_embeddings.npy)

NumPy array of shape `(N_products, embedding_dim)`
- Each row represents one product
- Values are floating point numbers
- Typically normalized (L2 norm = 1)

### Interaction Matrix (interaction_matrix.npz)

Sparse matrix (CSR format) of shape `(N_users, N_products)`
- Value = 1 if user interacted with product
- Value = 0 otherwise
- Or actual rating value (1-5) if using explicit feedback

## Sample Datasets

The `sample/` directory contains small datasets for testing and development:

- **Size**: 100 users, 500 products, ~1000 interactions
- **Purpose**: Quick testing without large data downloads
- **Usage**: See `examples/basic_usage.py`

## Loading Data

### Using Pandas

```python
import pandas as pd

# Load CSV files
users_df = pd.read_csv('data/raw/users.csv')
products_df = pd.read_csv('data/raw/products.csv')
interactions_df = pd.read_csv('data/raw/interactions.csv')
```

### Using NumPy

```python
import numpy as np
from scipy.sparse import load_npz

# Load embeddings
user_embeddings = np.load('data/processed/user_embeddings.npy')
product_embeddings = np.load('data/processed/product_embeddings.npy')

# Load sparse interaction matrix
interaction_matrix = load_npz('data/processed/interaction_matrix.npz')
```

## Creating Your Own Dataset

### Step 1: Collect Data

Gather user information, product metadata, and interaction logs from your system.

### Step 2: Clean Data

```python
import pandas as pd

# Remove duplicates
df = df.drop_duplicates()

# Handle missing values
df = df.fillna({'rating': 0, 'age': df['age'].median()})

# Filter inactive users (< 5 interactions)
user_counts = df['user_id'].value_counts()
active_users = user_counts[user_counts >= 5].index
df = df[df['user_id'].isin(active_users)]
```

### Step 3: Generate Embeddings

```python
from src.utils.encoders import TFIDFEncoder

# For products
encoder = TFIDFEncoder(max_features=512)
product_texts = products_df['name'] + ' ' + products_df['description']
product_embeddings = encoder.fit_transform(product_texts.tolist())

# Save
np.save('data/processed/product_embeddings.npy', product_embeddings)
```

### Step 4: Create Interaction Matrix

```python
import numpy as np
from scipy.sparse import csr_matrix

# Create sparse matrix
n_users = interactions_df['user_id'].max() + 1
n_products = interactions_df['product_id'].max() + 1

interaction_matrix = csr_matrix(
    (
        interactions_df['rating'].values,
        (interactions_df['user_id'].values, interactions_df['product_id'].values)
    ),
    shape=(n_users, n_products)
)

# Save
from scipy.sparse import save_npz
save_npz('data/processed/interaction_matrix.npz', interaction_matrix)
```

## Public Datasets

Here are some public datasets you can use:

### MovieLens

- **URL**: https://grouplens.org/datasets/movielens/
- **Description**: Movie ratings from MovieLens website
- **Sizes**: 100K, 1M, 10M, 25M ratings
- **Format**: CSV files with user-movie-rating triplets

### Amazon Product Data

- **URL**: http://jmcauley.ucsd.edu/data/amazon/
- **Description**: Product reviews and metadata
- **Categories**: Electronics, Books, Clothing, etc.
- **Format**: JSON files

### Netflix Prize

- **URL**: https://www.kaggle.com/netflix-inc/netflix-prize-data
- **Description**: Historical movie ratings
- **Size**: 100M ratings
- **Format**: CSV files

### Yelp Dataset

- **URL**: https://www.yelp.com/dataset
- **Description**: Business reviews and user data
- **Size**: 8M reviews, 200K businesses
- **Format**: JSON files

## Data Privacy

⚠️ **Important**: Never commit real user data to version control!

- Add sensitive data files to `.gitignore`
- Use anonymized/synthetic data for development
- Follow GDPR/privacy regulations
- Get user consent for data usage

## Data Preprocessing Script

See `src/utils/preprocessing.py` for utilities to:
- Clean and normalize data
- Handle missing values
- Split train/test sets
- Create embeddings
- Generate interaction matrices

## Questions?

If you have questions about data formats or need help with your dataset, please open an issue on GitHub.
