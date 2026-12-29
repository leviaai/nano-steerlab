"""Where things are. The add-on lies in ENGINE/addons/steerlab; MODEL is the folder of Mistral 5 Nano (env MODEL, as for the server); DATA is where texts, recordings, SAEs and vectors go (env STEERLAB_DATA, default ./work)."""
import os
HOME=os.path.dirname(os.path.dirname(os.path.realpath(__file__))); ENGINE=os.environ.get('STEERLAB_ENGINE') or os.path.dirname(os.path.dirname(HOME)); MODEL=os.environ.get('MODEL') or os.path.join(ENGINE,'models','Mistral-5-Nano')
DATA=os.path.abspath(os.environ.get('STEERLAB_DATA') or os.path.join(HOME,'work')); RAW=os.path.join(DATA,'raw')+'/'; URL=os.environ.get('STEERLAB_URL','http://127.0.0.1:18081/v1/')
