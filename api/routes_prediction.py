# FILE 8: app/routes/prediction.py - Core Prediction Endpoints
"""
Main prediction endpoints for anomaly detection
"""

from flask import Blueprint, request, jsonify, current_app, send_file
from flask_jwt_extended import jwt_required, get_jwt_identity
from werkzeug.utils import secure_filename
import pandas as pd
import os
from datetime import datetime
from app.services.prediction_service import PredictionService
from app.services.kpi_service import KPIService
from app.utils.validators import validate_csv_structure, validate_batch_data
from app.utils.file_handler import save_uploaded_file, allowed_file, cleanup_file
from app.utils.decorators import limiter
import logging

prediction_bp = Blueprint('prediction', __name__)
logger = logging.getLogger(__name__)

@prediction_bp.route('/file', methods=['POST'])
@jwt_required()
@limiter.limit("10 per minute")
def predict_from_file():
    """
    Predict anomalies from uploaded CSV file
    ---
    Form Data:
        file (file): CSV file with CBPM data
        include_kpis (bool): Include all 13 KPIs (default: true)
        generate_report (bool): Generate PDF report (default: false)
        threshold (float): Custom confidence threshold (optional)
    
    Returns:
        200: Prediction results with KPIs
        400: Invalid file or data structure
        413: File too large
        500: Prediction error
    """
    try:
        user_id = get_jwt_identity()
        
        # Validate file presence
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Only CSV files allowed'}), 400
        
        # Get options
        include_kpis = request.form.get('include_kpis', 'true').lower() == 'true'
        generate_report = request.form.get('generate_report', 'false').lower() == 'true'
        custom_threshold = request.form.get('threshold', type=float)
        
        # Save file temporarily
        filepath = save_uploaded_file(file, user_id)
        
        try:
            # Read CSV
            df = pd.read_csv(filepath)
            logger.info(f"User {user_id} uploaded CSV with {len(df)} rows")
            
            # Validate structure
            is_valid, errors = validate_csv_structure(df)
            if not is_valid:
                return jsonify({
                    'error': 'Invalid CSV structure',
                    'details': errors,
                    'expected_columns': PredictionService.get_required_columns()
                }), 400
            
            # Check size limit
            if len(df) > current_app.config['BATCH_SIZE_LIMIT']:
                return jsonify({
                    'error': f'File too large. Maximum {current_app.config["BATCH_SIZE_LIMIT"]} rows allowed'
                }), 400
            
            # Run prediction
            start_time = datetime.utcnow()
            
            result = PredictionService.predict_from_dataframe(
                df=df,
                include_kpis=include_kpis,
                threshold=custom_threshold,
                user_id=user_id
            )
            
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            
            # Add metadata
            result['metadata'] = {
                'user_id': user_id,
                'filename': secure_filename(file.filename),
                'rows_processed': len(df),
                'processing_time_seconds': round(processing_time, 3),
                'timestamp': datetime.utcnow().isoformat()
            }
            
            logger.info(f"Prediction completed: {result['summary']['total_anomalies']} anomalies in {processing_time}s")
            
            # Generate PDF report if requested
            if generate_report and result['success']:
                from app.services.report_service import ReportService
                report_path = ReportService.generate_pdf_report(result, user_id)
                result['report_url'] = f'/api/v1/predict/report/{os.path.basename(report_path)}'
            
            return jsonify(result), 200
            
        finally:
            # Cleanup uploaded file
            cleanup_file(filepath)
    
    except pd.errors.ParserError as e:
        logger.error(f"CSV parse error: {str(e)}")
        return jsonify({
            'error': 'Invalid CSV format',
            'details': str(e)
        }), 400
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        return jsonify({
            'error': 'Prediction failed',
            'details': str(e) if current_app.debug else 'Internal server error'
        }), 500


@prediction_bp.route('/batch', methods=['POST'])
@jwt_required()
@limiter.limit("20 per minute")
def predict_batch():
    """
    Predict anomalies from JSON data array
    ---
    Request Body:
        data (array): Array of data objects
        include_kpis (bool): Include all 13 KPIs
        threshold (float): Custom confidence threshold
    
    Returns:
        200: Prediction results
        400: Invalid data structure
        500: Prediction error
    """
    try:
        user_id = get_jwt_identity()
        payload = request.get_json()
        
        if not payload or 'data' not in payload:
            return jsonify({'error': 'Missing "data" field in request body'}), 400
        
        # Validate data structure
        is_valid, errors = validate_batch_data(payload['data'])
        if not is_valid:
            return jsonify({
                'error': 'Invalid data structure',
                'details': errors
            }), 400
        
        # Convert to DataFrame
        df = pd.DataFrame(payload['data'])
        
        if len(df) > current_app.config['BATCH_SIZE_LIMIT']:
            return jsonify({
                'error': f'Batch too large. Maximum {current_app.config["BATCH_SIZE_LIMIT"]} rows allowed'
            }), 400
        
        # Options
        include_kpis = payload.get('include_kpis', True)
        threshold = payload.get('threshold')
        
        logger.info(f"User {user_id} batch prediction: {len(df)} rows")
        
        # Run prediction
        start_time = datetime.utcnow()
        
        result = PredictionService.predict_from_dataframe(
            df=df,
            include_kpis=include_kpis,
            threshold=threshold,
            user_id=user_id
        )
        
        processing_time = (datetime.utcnow() - start_time).total_seconds()
        
        result['metadata'] = {
            'user_id': user_id,
            'rows_processed': len(df),
            'processing_time_seconds': round(processing_time, 3),
            'timestamp': datetime.utcnow().isoformat()
        }
        
        logger.info(f"Batch prediction completed in {processing_time}s")
        
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}", exc_info=True)
        return jsonify({
            'error': 'Batch prediction failed',
            'details': str(e) if current_app.debug else 'Internal server error'
        }), 500


@prediction_bp.route('/single', methods=['POST'])
@jwt_required()
@limiter.limit("50 per minute")
def predict_single():
    """
    Predict single data point
    ---
    Request Body:
        (object): Single data point with required features
    
    Returns:
        200: Prediction result for single point
        400: Invalid data
    """
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        # Convert to DataFrame (single row)
        df = pd.DataFrame([data])
        
        result = PredictionService.predict_single(df, user_id)
        
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Single prediction error: {str(e)}")
        return jsonify({'error': 'Prediction failed', 'details': str(e)}), 500


@prediction_bp.route('/kpis', methods=['GET'])
@jwt_required()
def get_kpis_info():
    """
    Get information about all 13 KPIs
    ---
    Returns:
        200: KPI descriptions and formulas
    """
    try:
        kpis = KPIService.get_all_kpi_descriptions()
        return jsonify({
            'kpis': kpis,
            'total_count': len(kpis)
        }), 200
        
    except Exception as e:
        logger.error(f"Get KPIs error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve KPI information'}), 500


@prediction_bp.route('/history', methods=['GET'])
@jwt_required()
def get_prediction_history():
    """
    Get prediction history for current user
    ---
    Query Parameters:
        limit (int): Number of records to return (default: 10, max: 100)
        offset (int): Pagination offset (default: 0)
        from_date (str): Filter from date (ISO format)
        to_date (str): Filter to date (ISO format)
    
    Returns:
        200: Prediction history
    """
    try:
        user_id = get_jwt_identity()
        
        limit = min(int(request.args.get('limit', 10)), 100)
        offset = int(request.args.get('offset', 0))
        from_date = request.args.get('from_date')
        to_date = request.args.get('to_date')
        
        history = PredictionService.get_user_history(
            user_id=user_id,
            limit=limit,
            offset=offset,
            from_date=from_date,
            to_date=to_date
        )
        
        return jsonify({
            'history': history,
            'count': len(history),
            'limit': limit,
            'offset': offset
        }), 200
        
    except Exception as e:
        logger.error(f"Get history error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve history'}), 500


@prediction_bp.route('/export/<prediction_id>', methods=['GET'])
@jwt_required()
def export_prediction(prediction_id):
    """
    Export prediction results as CSV
    ---
    Path Parameters:
        prediction_id (str): Prediction ID to export
    
    Returns:
        200: CSV file download
        404: Prediction not found
    """
    try:
        user_id = get_jwt_identity()
        
        csv_path = PredictionService.export_prediction_csv(prediction_id, user_id)
        
        if not csv_path or not os.path.exists(csv_path):
            return jsonify({'error': 'Prediction not found'}), 404
        
        return send_file(
            csv_path,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'prediction_{prediction_id}.csv'
        )
        
    except Exception as e:
        logger.error(f"Export error: {str(e)}")
        return jsonify({'error': 'Export failed'}), 500


@prediction_bp.route('/schema', methods=['GET'])
def get_data_schema():
    """
    Get expected data schema for predictions
    ---
    Returns:
        200: Schema definition with required columns and types
    """
    schema = PredictionService.get_data_schema()
    return jsonify(schema), 200
