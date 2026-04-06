from flask import Flask, request, jsonify
import ctnn_5r_ai_designers_DE_inference
from flask_cors import CORS # Import CORS

app = Flask(__name__)
CORS(app) # Enable CORS for all routes
# import your_synthesis_algorithm_module

server_interface = ctnn_5r_ai_designers_DE_inference.ServerInterface()

@app.route('/api/synthesize_five_bar', methods=['POST'])
def synthesize():
    # 1. Receive the JSON data from the browser Canvas UI
    data = request.get_json()
    ellipses_data = data.get('ellipses', [])
    
    # 2. Process the data (Print it to terminal just to verify for now)
    print("Received ellipses from frontend:", ellipses_data[0]['cx'])
    
    five_bar_dim_pred = server_interface.predict_five_bar(ellipses_data)

    # Loop through and run your math
    # for ell in ellipses_data:
    #     cx, cy = ell['cx'], ell['cy']
    #     rx, ry = ell['rx'], ell['ry']
    #     rotation = ell['rotation']
    #     your_synthesis_algorithm_module.calculate(cx, cy, rx, ry, rotation)
    
    # 3. Create some dummy results to send back
    
    print(five_bar_dim_pred)
    
    results = {
        "status": "success",
        "message": "Five-bar synthesized successfully!",
        "linkage_points": five_bar_dim_pred.tolist() # Replace with real math
    }
    
    # 4. Send back to the Javascript UI
    return jsonify(results)

if __name__ == '__main__':
    # Runs the server locally on port 5000
    app.run(debug=True, port=5000)
