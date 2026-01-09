# FILE 2: wsgi.py - Production WSGI Entry Point
"""
WSGI entry point for production deployment
Used by Gunicorn, uWSGI, etc.
"""

import os
from app import create_app

app = create_app(os.getenv('FLASK_ENV', 'production'))

if __name__ == "__main__":
    app.run()
