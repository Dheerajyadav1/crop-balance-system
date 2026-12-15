import os

# Set before application import; never inherit a developer's remote database URL.
os.environ["DATABASE_URL"] = "sqlite://"
