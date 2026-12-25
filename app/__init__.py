"""FormLens. Loads settings from a .env file in the project folder, if present."""
from dotenv import load_dotenv

load_dotenv()  # real environment variables still win over the file
