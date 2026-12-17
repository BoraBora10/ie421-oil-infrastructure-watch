"""Parse the EIA's Monday–Friday daily table. Emit a candidate snapshot on stdout."""

from datetime import datetime, timedelta
import re

SOURCE = "https://www.eia.gov/dnav/pet/hist/RBRTED.htm"


def extract(html):
    lines = ["date,usd_per_barrel"]
    for block in html.split("<tr>"):
        match = re.search(r"(202[345] [A-Z][a-z]{2}- *\d+) to ", block)
        if not match:
            continue
        monday = datetime.strptime(match[1].replace("- ", "-"), "%Y %b-%d").date()
        if monday.isoformat() > "2025-04-30":
            continue
        cells = re.findall(r"<td class='B3'>(.*?)</td>", block)
        if monday.weekday() or len(cells) != 5:
            raise ValueError("Unexpected EIA weekly row")
        for offset, cell in enumerate(cells):
            day = (monday + timedelta(days=offset)).isoformat()
            if cell.strip() and day <= "2025-04-30":
                lines.append(f"{day},{float(cell):.2f}")
    if len(lines) < 500:
        raise ValueError("Incomplete price table")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import requests

    response = requests.get(SOURCE, timeout=30)
    response.raise_for_status()
    print(extract(response.text), end="")
