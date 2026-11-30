import os
import re
import time
import unicodedata
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://es.wikipedia.org"
LISTA_URL = f"{BASE_URL}/wiki/Anexo:Pel%C3%ADculas_con_las_mayores_recaudaciones"
HEADERS = {
    "User-Agent": "ProyectoRAG_Top100Peliculas/1.0 (guillermo.cri.gru.pol@gmail.com)"
}
CARPETA_SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
LIMITE_PELICULAS = 100  # Puedes subirlo a 100 cuando verifiques el formato

# Campos clave que queremos rescatar de la ficha técnica (Infobox)
# Presupuesto, Recaudación y Distribución se toman como principales desde la tabla del Anexo
CAMPOS_INFOBOX = [
    "Dirección", "Producción", "Guion", "Protagonistas",
    "Género", "Productora", "Franquicia", "Precedida por", "Sucedida por"
]

# Secciones finales a partir de las cuales dejamos de extraer contenido
SECCIONES_CORTE = {
    "véase también", "referencias", "enlaces externos", "notas", "bibliografía"
}


def limpiar_texto(texto: str) -> str:
    """Elimina referencias como [1], [nota 1], [a] y normaliza espacios."""
    texto = re.sub(
        r"\[\d+\]|\[nota\s*\d+\]|\[cita requerida\]|\[[a-z]\]",
        "",
        texto,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", texto).strip()


def limpiar_nodos_ocultos(raiz) -> None:
    """Elimina spans ocultos de ordenamiento, referencias y botones de edición."""
    for tag in raiz.select(
        "style, script, sup.reference, .mw-editsection, .sortkey, "
        "[style*='display:none'], [style*='display: none']"
    ):
        tag.decompose()


def generar_slug(titulo: str) -> str:
    """Genera un nombre de archivo limpio sin tildes ni caracteres especiales."""
    sin_tildes = unicodedata.normalize("NFKD", titulo).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", sin_tildes.lower()).strip("_")


def obtener_enlaces_top100(session: requests.Session, limite: int) -> list[dict]:
    resp = session.get(LISTA_URL, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    tabla = soup.find("table", class_="wikitable")
    if not tabla:
        return []

    limpiar_nodos_ocultos(tabla)
    peliculas = []

    for fila in tabla.find_all("tr")[1:]:
        celdas = fila.find_all(["td", "th"])
        if len(celdas) < 8:
            continue

        enlace = celdas[1].find("a", href=True)
        if not enlace:
            continue

        url = urljoin(BASE_URL, enlace["href"])
        if not url.startswith(f"{BASE_URL}/wiki/"):
            continue

        peliculas.append({
            "ranking": limpiar_texto(celdas[0].get_text()),
            "titulo": limpiar_texto(enlace.get_text()),
            "url": url,
            "recaudacion_mundial": limpiar_texto(celdas[2].get_text()),
            "recaudacion_eeuu": limpiar_texto(celdas[3].get_text()),
            "recaudacion_internacional": limpiar_texto(celdas[4].get_text()),
            "presupuesto": limpiar_texto(celdas[5].get_text()),
            "distribuidora": limpiar_texto(celdas[6].get_text()),
            "anio": limpiar_texto(celdas[7].get_text()),
        })
        if len(peliculas) >= limite:
            break

    return peliculas


def extraer_valor_celda(td) -> str:
    """Extrae el texto limpio de una celda de infobox sin comas fantasma."""
    items = td.find_all("li")
    if items:
        partes = [limpiar_texto(li.get_text(" ")) for li in items]
        return ", ".join(p for p in partes if p)

    for br in td.find_all("br"):
        br.replace_with(", ")

    texto = limpiar_texto(td.get_text(" "))
    return re.sub(r"\s*,\s*(?:,\s*)*", ", ", texto).strip(" ,")


def extraer_pelicula(session: requests.Session, info: dict) -> str:
    ficha = {}
    secciones_md = []

    if "redlink=1" not in info["url"]:
        resp = session.get(info["url"], timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # 1. Extraer ficha técnica (Infobox) antes de limpiar tablas del cuerpo
        infobox = soup.find("table", class_="infobox")
        if infobox:
            limpiar_nodos_ocultos(infobox)
            for fila in infobox.find_all("tr"):
                th = fila.find("th")
                td = fila.find("td")
                if th and td:
                    clave = limpiar_texto(th.get_text())
                    if any(c.lower() in clave.lower() for c in CAMPOS_INFOBOX):
                        valor = extraer_valor_celda(td)
                        if valor:
                            ficha[clave] = valor

        # 2. Limpiar el contenido principal de tablas, avisos y elementos ocultos
        contenido = soup.select_one("#mw-content-text .mw-parser-output")
    else:
        contenido = None

    if contenido:
        limpiar_nodos_ocultos(contenido)
        for ruido in contenido.select(
            "table, .infobox, .navbox, .metadata, .ambox, .mbox-small, "
            ".hatnote, .reflist, .mw-references-wrap, .toc, figure"
        ):
            ruido.decompose()

        seccion_actual = "Introducción"
        nivel_actual = "##"
        h2_pendiente = None
        buffer = []

        def volcar_seccion():
            nonlocal h2_pendiente
            if buffer:
                encabezado = f"{nivel_actual} {seccion_actual}"
                if nivel_actual == "###" and h2_pendiente:
                    encabezado = f"## {h2_pendiente}\n\n{encabezado}"
                    h2_pendiente = None
                elif nivel_actual == "##":
                    h2_pendiente = None
                secciones_md.append(f"{encabezado}\n\n" + "\n\n".join(buffer))

        for elem in contenido.find_all(["h2", "h3", "p", "ul", "ol"]):
            if elem.name in ("h2", "h3"):
                volcar_seccion()
                titulo_sec = limpiar_texto(elem.get_text().replace("[editar]", ""))
                if elem.name == "h2" and titulo_sec.lower() in SECCIONES_CORTE:
                    buffer = []
                    break
                if elem.name == "h2":
                    h2_pendiente = titulo_sec
                seccion_actual = titulo_sec
                nivel_actual = "##" if elem.name == "h2" else "###"
                buffer = []

            elif elem.name == "p":
                if elem.find_parent("li"):
                    continue
                txt = limpiar_texto(elem.get_text())
                if len(txt) > 40:
                    buffer.append(txt)

            elif elem.name in ("ul", "ol"):
                if elem.find_parent(["ul", "ol"]):
                    continue
                items = []
                for li in elem.find_all("li", recursive=False):
                    txt = limpiar_texto(li.get_text(" "))
                    if len(txt) > 10:
                        items.append(f"- {txt}")
                if items:
                    buffer.append("\n".join(items))

        volcar_seccion()

    # 3. Armar el Markdown estructurado
    lineas = [
        f"# {info['titulo']}",
        "",
        "## Ficha técnica",
        f"- **Ranking histórico de recaudación:** #{info['ranking']}",
        f"- **Año:** {info['anio']}",
        f"- **Recaudación mundial:** {info['recaudacion_mundial']}",
        f"- **Recaudación en EE. UU.:** {info['recaudacion_eeuu']}",
        f"- **Recaudación internacional (fuera de EE. UU.):** {info['recaudacion_internacional']}",
        f"- **Presupuesto:** {info['presupuesto']}",
        f"- **Distribuidora(s):** {info['distribuidora']}",
        f"- **Fuente:** {info['url']}",
    ]
    for k, v in ficha.items():
        lineas.append(f"- **{k}:** {v}")

    cuerpo = "\n\n".join(secciones_md)
    return "\n".join(lineas) + ("\n\n" + cuerpo if cuerpo else "") + "\n"


def main():
    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    with requests.Session() as session:
        session.headers.update(HEADERS)
        peliculas = obtener_enlaces_top100(session, LIMITE_PELICULAS)
        print(f"Encontradas {len(peliculas)} películas. Iniciando descarga...")

        for p in peliculas:
            slug = generar_slug(p["titulo"])
            ruta = os.path.join(CARPETA_SALIDA, f"{p['ranking'].zfill(3)}_{slug}.md")

            try:
                md = extraer_pelicula(session, p)
                with open(ruta, "w", encoding="utf-8") as f:
                    f.write(md)
                print(f"[OK] {ruta} ({len(md.split())} palabras)")
            except Exception as e:
                print(f"[ERROR] {p['titulo']}: {e}")

            time.sleep(0.5)  # Pausa amable con los servidores de Wikipedia


if __name__ == "__main__":
    main()
