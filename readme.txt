- hay que tener python o python3 i Flask i pip
python3 --version
pip3 --version


- cambia al directorio
  cd directorio
  ls


- crear entorno python3 -m venv .nombre_del_entorno  ojo el punto
 python3 -m venv .venv
 source myenv/bin/activate

- en windows  myenv\Scripts\activate

- intalar imports
 pip install -r requirements.txt

 Te metes en el directorio del Project con la estructura creada y ejecutas:
    python app.py
    o python3 app.py

Arranca la pagina en http://127.0.0.1:5000/



-------------------------------------------



otras ordenes utiles

- memoria
sudo sync
sync; echo 1 > /proc/sys/vm/drop_caches

- bloqueo puerto
kill -9 numproceso






Necesitamos Flask como servidor:
    pip install flask
    pip show flask
