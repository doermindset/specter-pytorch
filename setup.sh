set -e

INSTALL_REQUIREMENTS=0

if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
fi

if [ ! -d .venv ] || [ -z "$(find .venv -mindepth 1 -print -quit)" ]; then
  if ! python3 -m venv .venv; then
    echo "Could not create .venv. On Ubuntu/Debian, install python3-venv and run setup again."
    exit 1
  fi
  INSTALL_REQUIREMENTS=1
fi

source .venv/bin/activate

if [ "$INSTALL_REQUIREMENTS" -eq 1 ]; then
  echo "Installing requirements"
  python3 -m pip install -r requirements.txt
  # if you don't have a nvidia gpu, remove --index-url from torch installation and cuml. Check also your cuda version
  python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu129
  python3 -m pip install "cuml-cu12==26.6.*"
fi

mkdir -p data

if [ ! -s data/train.pkl ] || [ ! -s data/val.pkl ]; then
  echo "Downloading specter legacy train and val dataset (19.1 GB needed)"
  wget -O data/train.pkl https://ai2-s2-research-public.s3-us-west-2.amazonaws.com/specter/training-data/train.pkl
  wget -O data/val.pkl https://ai2-s2-research-public.s3-us-west-2.amazonaws.com/specter/training-data/val.pkl
fi

if [ ! -s data/train_converted.pkl ]; then
  echo "Converting legacy train dataset to tokenized dictionaries"
  python3 convert_legacy_pkl.py --input data/train.pkl --output data/train_converted.pkl
  rm data/train.pkl
fi

if [ ! -s data/val_converted.pkl ]; then
  echo "Converting legacy val dataset to tokenized dictionaries"
  python3 convert_legacy_pkl.py --input data/val.pkl --output data/val_converted.pkl
  rm data/val.pkl
fi

if [ ! -d data/scidocs ] || [ -z "$(find data/scidocs -mindepth 1 -print -quit)" ]; then
  echo "Downloading scidocs dataset for evaluation"
  mkdir -p data/scidocs
  aws s3 sync --no-sign-request s3://ai2-s2-research-public/specter/scidocs/ data/scidocs/
fi

# keep only MAG, MESH, and their shared metadata file
find data/scidocs -mindepth 1 -maxdepth 1 \
  ! -name mag \
  ! -name mesh \
  ! -name paper_metadata_mag_mesh.json \
  -exec rm -rf {} +

if [ ! -s data/train_converted_sample.pkl ] || [ ! -s data/train_converted_sample.pkl ] || [ ! -s data/scidocs/paper_metadata_mag_mesh_sample.json ]; then
  echo "Creating sample dataset"
  python3 make_sample_data.py
fi

echo "Setup completed"