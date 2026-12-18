"""AAVAIL monthly revenue forecasting service.

A small, production-shaped package that ingests the AAVAIL invoice JSON
exports, engineers features for a 30-day-ahead revenue forecast, trains and
compares several models, serves predictions through a Flask API and monitors
post-deployment performance.
"""

__version__ = "1.0.0"
