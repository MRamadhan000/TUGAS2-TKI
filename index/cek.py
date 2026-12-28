"""
cek_inverted.py
Alat bantu untuk mengecek inverted index (inverted.json).

Format file yang diharapkan:
{
    "cerdas": [ {"doc_id": "D1", "tf": 68}, {"doc_id": "D2", "tf": 21}, ... ],
    "kata_lain": [ ... ]
}

Cara pakai:
    python cek_inverted.py                  -> membaca inverted.json di folder yang sama
    python cek_inverted.py path/ke/file.json
"""

import json
import sys
import difflib
from collections import defaultdict


def muat_index(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Rapikan: pastikan tiap term -> dict {doc_id: tf}
    index = {}
    for term, postings in data.items():
        index[term.lower()] = {p["doc_id"]: p["tf"] for p in postings}
    return index


def statistik(index):
    semua_doc = set()
    for postings in index.values():
        semua_doc.update(postings.keys())
    print(f"Jumlah term unik : {len(index)}")
    print(f"Jumlah dokumen   : {len(semua_doc)}")
    print(f"Daftar dokumen   : {', '.join(sorted(semua_doc, key=urut_doc))}")


def urut_doc(doc_id):
    """Urutkan D2 sebelum D10."""
    angka = "".join(c for c in doc_id if c.isdigit())
    return (int(angka) if angka else 0, doc_id)


def daftar_kata(index, awalan="", batas=None):
    """Tampilkan term beserta df (jumlah dokumen) dan total tf."""
    hasil = [t for t in index if t.startswith(awalan)]
    hasil.sort()
    if batas:
        hasil = hasil[:batas]
    print(f"{'No':<5}{'Term':<25}{'df':<6}{'total tf'}")
    print("-" * 46)
    for i, t in enumerate(hasil, 1):
        df = len(index[t])
        total = sum(index[t].values())
        print(f"{i:<5}{t:<25}{df:<6}{total}")
    print(f"\nMenampilkan {len(hasil)} term.")


def term_teratas(index, n=20, berdasarkan="df"):
    kunci = (lambda t: len(index[t])) if berdasarkan == "df" else (lambda t: sum(index[t].values()))
    urut = sorted(index, key=kunci, reverse=True)[:n]
    print(f"Top {n} term berdasarkan {'document frequency' if berdasarkan == 'df' else 'total tf'}:")
    print(f"{'Term':<25}{'df':<6}{'total tf'}")
    print("-" * 40)
    for t in urut:
        print(f"{t:<25}{len(index[t]):<6}{sum(index[t].values())}")


def cari(index, kata_list):
    # Pisahkan kata yang ada dan tidak ada di index
    ada, tidak_ada = [], []
    for k in kata_list:
        (ada if k in index else tidak_ada).append(k)

    for k in tidak_ada:
        saran = difflib.get_close_matches(k, index.keys(), n=5, cutoff=0.6)
        print(f"[!] '{k}' tidak ada di index.", end="")
        if saran:
            print(f" Mungkin maksud: {', '.join(saran)}")
        else:
            print(" (tidak ada kata yang mirip)")

    if not ada:
        return

    # Detail per kata
    print()
    for k in ada:
        postings = index[k]
        print(f"Kata '{k}' muncul di {len(postings)} dokumen:")
        for doc, tf in sorted(postings.items(), key=lambda x: -x[1]):
            print(f"   {doc:<8} tf = {tf}")
        print()

    if len(ada) < 2:
        return

    # Gabungan untuk 2 kata atau lebih
    set_doc = [set(index[k].keys()) for k in ada]
    gabungan = set.union(*set_doc)       # OR: minimal satu kata
    irisan = set.intersection(*set_doc)  # AND: semua kata

    print("=" * 50)
    print(f"Kata dicari: {', '.join(ada)}")
    print("=" * 50)

    print(f"\n[AND] Dokumen yang mengandung SEMUA kata ({len(irisan)} dokumen):")
    if irisan:
        baris = []
        for d in irisan:
            rincian = {k: index[k][d] for k in ada}
            baris.append((d, rincian, sum(rincian.values())))
        for d, rincian, total in sorted(baris, key=lambda x: -x[2]):
            teks = ", ".join(f"{k}={tf}" for k, tf in rincian.items())
            print(f"   {d:<8} {teks}  (total tf = {total})")
    else:
        print("   (tidak ada)")

    print(f"\n[OR] Dokumen yang mengandung MINIMAL SATU kata ({len(gabungan)} dokumen):")
    baris = []
    for d in gabungan:
        rincian = {k: index[k].get(d, 0) for k in ada}
        jumlah_kata_cocok = sum(1 for v in rincian.values() if v > 0)
        baris.append((d, rincian, jumlah_kata_cocok, sum(rincian.values())))
    for d, rincian, cocok, total in sorted(baris, key=lambda x: (-x[2], -x[3])):
        teks = ", ".join(f"{k}={tf}" for k, tf in rincian.items())
        print(f"   {d:<8} {teks}  (cocok {cocok}/{len(ada)} kata)")


BANTUAN = """
Perintah:
  <kata>              cari satu kata, contoh: cerdas
  <kata1> <kata2> ... cari beberapa kata sekaligus (tampil AND dan OR)
  /list               tampilkan semua term
  /list <awalan>      tampilkan term berawalan tertentu, contoh: /list ker
  /top <n>            n term dengan df terbanyak, contoh: /top 20
  /toptf <n>          n term dengan total tf terbesar
  /stat               statistik index
  /bantuan            tampilkan bantuan ini
  /keluar             keluar
"""


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "./index/inverted_index.json"
    try:
        index = muat_index(path)
    except FileNotFoundError:
        print(f"File '{path}' tidak ditemukan. Letakkan di folder yang sama atau beri path sebagai argumen.")
        return
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        print(f"Format file tidak sesuai: {e}")
        return

    print(f"File '{path}' berhasil dimuat.")
    statistik(index)
    print(BANTUAN)

    while True:
        try:
            masukan = input("\ncari> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nSampai jumpa.")
            break

        if not masukan:
            continue

        bagian = masukan.split()
        perintah = bagian[0]

        if perintah in ("/keluar", "/exit", "/q"):
            print("Sampai jumpa.")
            break
        elif perintah == "/bantuan":
            print(BANTUAN)
        elif perintah == "/stat":
            statistik(index)
        elif perintah == "/list":
            daftar_kata(index, awalan=bagian[1] if len(bagian) > 1 else "")
        elif perintah in ("/top", "/toptf"):
            n = int(bagian[1]) if len(bagian) > 1 and bagian[1].isdigit() else 20
            term_teratas(index, n, "df" if perintah == "/top" else "tf")
        elif perintah.startswith("/"):
            print("Perintah tidak dikenal. Ketik /bantuan.")
        else:
            cari(index, bagian)


if __name__ == "__main__":
    main()