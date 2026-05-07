import socket
import os
import threading
import logging
import requests
import json
from model.pipeline import DiskFailurePipeline

HOST = '0.0.0.0'
PORT = 8080
BUFFER_SIZE = 4096

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

pipeline = None
pipeline_lock = threading.Lock()

def handle_client(client_socket, client_address):
    try:
        logging.info(f"Connection from {client_address}")
        data = b''
        while True:
            part = client_socket.recv(BUFFER_SIZE)
            if not part:
                break
            data += part
            if len(part) < BUFFER_SIZE:
                break  # Assume client sent all data

        try:
            payload = json.loads(data.decode())
            if isinstance(payload, list):
                payload = payload[0]
            elif not isinstance(payload, dict):
                raise ValueError("Payload must be a dict or list of dicts")
        except Exception as e:
            logging.error(f"Invalid data from {client_address}: {e}")
            client_socket.sendall(b'ERROR: Invalid data format')
            return

        client_socket.sendall(b'OK')

        with pipeline_lock:
            result = pipeline.predict_single(
                Critical_Warning=payload["Critical_Warning"],
                Temperature_Celsius=payload["Temperature_Celsius"],
                Available_Spare_Percent=payload["Available_Spare_Percent"],
                Available_Spare_Threshold_Percent=payload["Available_Spare_Threshold_Percent"],
                Percentage_Used=payload["Percentage_Used"],
                Data_Units_Read_TB=payload["Data_Units_Read_TB"],
                Data_Units_Written_TB=payload["Data_Units_Written_TB"],
                Host_Read_Commands=payload["Host_Read_Commands"],
                Host_Write_Commands=payload["Host_Write_Commands"],
                Controller_Busy_Time_Minutes=payload["Controller_Busy_Time_Minutes"],
                Power_Cycles=payload["Power_Cycles"],
                Power_On_Hours=payload["Power_On_Hours"],
                Unsafe_Shutdowns=payload["Unsafe_Shutdowns"],
                Media_Data_Integrity_Errors=payload["Media_Data_Integrity_Errors"],
                Error_Information_Log_Entries=payload["Error_Information_Log_Entries"],
                Warning_Comp_Temperature_Time_Minutes=payload["Warning_Comp_Temperature_Time_Minutes"],
                Critical_Comp_Temperature_Time_Minutes=payload["Critical_Comp_Temperature_Time_Minutes"]
            )
        logging.info(f"Prediction result for {client_address}: {result}")

        # Push to Firebase Realtime Database
        try:
            firebase_url = f"https://api-sec-434ee-default-rtdb.firebaseio.com/predicition/{payload['NodeName']}.json"
            data_to_push = {
                "payload": payload,
                "result": result
            }
            response = requests.put(firebase_url, json=data_to_push, timeout=5)
            if response.status_code == 200:
                logging.info(f"Successfully pushed prediction to Firebase for {client_address}")
            else:
                logging.error(f"Failed to push to Firebase: {response.status_code} {response.text}")
        except Exception as e:
            logging.error(f"Exception while pushing to Firebase: {e}")

    except Exception as e:
        logging.exception(f"Error handling client {client_address}: {e}")
        try:
            client_socket.sendall(b'ERROR: Internal server error')
        except Exception:
            pass
    finally:
        client_socket.close()
        logging.info(f"Connection closed for {client_address}")

def main():
    global pipeline
    try:
        if not os.path.exists('model/models/pipeline_metadata.json'):
            data_file = 'model/disk_failure_data.csv'
            pipeline = DiskFailurePipeline(model_type='logistic_regression', random_state=42)
            metrics = pipeline.train_pipeline(
                data=data_file,
                test_size=0.8,
                tune_hyperparameters=True,  # Set to False for faster training
                save_models=True,
                model_dir='model/models'
            )
            logging.info(metrics)
            logging.info("Training completed!")
        pipeline = DiskFailurePipeline.load_pipeline('model/models')
        logging.info("Loaded pipeline")
    except Exception as e:
        logging.critical(f"Failed to load pipeline: {e}")
        return

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((HOST, PORT))
    server_socket.listen(5)
    logging.info(f"Server listening on {HOST}:{PORT}")

    try:
        while True:
            client_socket, client_address = server_socket.accept()
            client_thread = threading.Thread(target=handle_client, args=(client_socket, client_address), daemon=True)
            client_thread.start()
    except KeyboardInterrupt:
        logging.info("Server shutting down...")
    finally:
        server_socket.close()

if __name__ == "__main__":
    main()
