import requests
from bs4 import BeautifulSoup

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


URL = "https://www.promtior.ai/"


# ----------------------------------------------------------
# Scraping
# Descargo datos del sitio para luego consultarlo localmente 
# ----------------------------------------------------------

def obtener_texto_sitio(url):
    print("Descargando sitio...")
    r = requests.get(url)

    soup = BeautifulSoup(r.text, "html.parser")    # Convierte el html en un arbol navegable
    texto = " ".join(soup.stripped_strings)        # Devuelve los textos sin espacios ni lineas en blanco en un array

    return texto


contenido = obtener_texto_sitio(URL)[:6000]        # Limito el tamaño para no tener problemas

print("Contenido cargado")

llm = ChatOllama(model="llama2")                   # Utilizo llama2 como modelo


# Paso el contextoo al modelo, lo cual le dice que debe hacer.
# de modo que solo se limite a lo que trae del sitio.

prompt = ChatPromptTemplate.from_template("""
El siguiente texto corresponde al contenido del sitio {url}.
Usa SOLO esta información para responder preguntas.
Si no está en el contenido, di "No encontrado en el sitio".

CONTENIDO:
{contenido}

Pregunta: {pregunta}
""")

chain = prompt | llm

# -----------------------------------
# Chat interactivo
# ----------------------------------

print("\nPregunta lo que quieras sobre Promtion.\n")

while True:
    q = input("Pregunta (salir para terminar): ")   # Lo que escribe el usuario

    if q.lower() == "salir":
        break

    respuesta = chain.invoke({
        "url": URL,
        "contenido": contenido,
        "pregunta": q
    })

    print("\nRespuesta:\n", respuesta.content)
