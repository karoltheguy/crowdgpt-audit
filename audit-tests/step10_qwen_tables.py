import re,sys,html
t=open(sys.argv[1],encoding="utf8",errors="ignore").read()
for tb in re.findall(r"<table.*?</table>",t,flags=re.S):
    rows=[[re.sub(r"\s+"," ",html.unescape(re.sub(r"<annotation.*?</annotation>|<[^>]+>"," ",c,flags=re.S))).strip() for c in re.findall(r"<t[dh].*?</t[dh]>",r,flags=re.S)] for r in re.findall(r"<tr.*?</tr>",tb,flags=re.S)]
    s=str(rows[:3])
    if re.search(r"0\.[56]B",s) and "MMLU" in str(rows):
        print("----"); [print(r) for r in rows[:22]]
