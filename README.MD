
python -c "  
from app import flask_app
flask_app.run(host='0.0.0.0', port=6000, debug=True)
"

To run embedded model on local

python -c "from embed_app import flask_app; flask_app.run(host='0.0.0.0', port=6001, debug=True)"
