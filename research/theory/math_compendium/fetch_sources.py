#!/usr/bin/env python3
"""Cache the freely accessible author sources used for definition links."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'verification/external_sources'
OUT.mkdir(exist_ok=True)
SOURCES = {
 'laplacian': ('Keenan Crane, Lecture 18: The Laplace-Beltrami Operator', 'https://brickisland.net/DDGSpring2021/wp-content/uploads/2020/04/DDG_458_SP20_Lecture18_LaplaceOperator.pdf'),
 'connection': ('Ben Andrews, Lecture 8: Connections', 'https://maths-people.anu.edu.au/andrews/DG/DG_chap8.pdf'),
 'tweedie': ('Bradley Efron, Tweedie formula and selection bias', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3325056/'),
 'kneedle': ('Satopaa et al., Finding a Kneedle in a Haystack', 'https://raghavan.usc.edu/papers/kneedle-simplex11.pdf'),
 'autodiff': ('JAX authors, The Autodiff Cookbook', 'https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html'),
 'asymptotic': ('NIST DLMF, Definitions of asymptotic approximations', 'https://dlmf.nist.gov/2.1'),
 'beta': ('Marco Taboga, Beta distribution', 'https://www.statlect.com/probability-distributions/beta-distribution'),
 'pfgm': ('Xu et al., PFGM++', 'https://arxiv.org/pdf/2302.04265'),
 'edm': ('Karras et al., Elucidating the Design Space of Diffusion-Based Generative Models', 'https://arxiv.org/pdf/2206.00364'),
 'dsb': ('De Bortoli et al., Diffusion Schrodinger Bridge with Applications to Score-Based Generative Modeling', 'https://arxiv.org/pdf/2106.01357'),
 'current': ('Chen, Georgiou and Pavon, On the Relation Between Optimal Transport and Schrodinger Bridges', 'https://arxiv.org/pdf/1412.4430'),
 'geodesicdef': ('Ben Andrews, Lecture 10: The Levi-Civita connection', 'https://maths-people.anu.edu.au/andrews/DG/DG_chap10.pdf'),
 'durrett': ('Rick Durrett, Probability: Theory and Examples, version 5', 'https://sites.math.duke.edu/~rtd/PTE/PTE5_011119.pdf'),
 'simon': ('Leon Simon, Introduction to Geometric Measure Theory', 'https://web.stanford.edu/class/math285/ts-gmt.pdf'),
 'lee': ('John M. Lee, Introduction to Smooth Manifolds, sample chapter 1', 'https://sites.math.washington.edu/~lee/Books/ISM/c01.pdf'),
 'hochman': ('Michael Hochman, Lectures on fractal geometry and dynamics', 'https://math.huji.ac.il/~mhochman/courses/fractals-2012/course-notes.march-25.pdf'),
 'metric': ('Ben Andrews, Lecture 9: Riemannian metrics', 'https://maths-people.anu.edu.au/andrews/DG/DG_chap9.pdf'),
 'geodesic': ('Ben Andrews, Lecture 11: Geodesics and completeness', 'https://maths-people.anu.edu.au/andrews/DG/DG_chap11.pdf'),
 'ricci': ('Ben Andrews, Lecture 16: Curvature', 'https://maths-people.anu.edu.au/andrews/DG/DG_chap16.pdf'),
 'extrinsic': ('Ben Andrews, Lecture 17: Extrinsic curvature', 'https://maths-people.anu.edu.au/andrews/DG/DG_chap17.pdf'),
 'gauss': ('Ben Andrews, Lecture 18: The Gauss and Codazzi equations', 'https://maths-people.anu.edu.au/andrews/DG/DG_chap18.pdf'),
 'score': ('Song et al., Score-Based Generative Modeling through SDEs', 'https://arxiv.org/pdf/2011.13456'),
 'fm': ('Lipman et al., Flow Matching for Generative Modeling', 'https://arxiv.org/pdf/2210.02747'),
 'nf': ('Rezende and Mohamed, Variational Inference with Normalizing Flows', 'https://proceedings.mlr.press/v37/rezende15.pdf'),
 'cnf': ('Chen et al., Neural Ordinary Differential Equations', 'https://arxiv.org/pdf/1806.07366'),
 'bridge': ('Christian Leonard, A survey of the Schrodinger problem', 'https://arxiv.org/pdf/1308.0215'),
 'flipd': ('Kamkari et al., A Geometric View of Data Complexity', 'https://arxiv.org/pdf/2406.03537'),
 'lidl': ('Tempczyk et al., LIDL', 'https://arxiv.org/pdf/2206.14882'),
 'hutch': ('Meyer et al., Hutch++: Optimal Stochastic Trace Estimation', 'https://arxiv.org/pdf/2010.09649'),
 'matrix': ('Petersen and Pedersen, The Matrix Cookbook', 'https://www2.imm.dtu.dk/pubdb/edoc/imm3274.pdf'),
 'bootstrap': ('Stanford STATS 200, Lecture 19: The bootstrap', 'https://web.stanford.edu/class/stats200/Lecture19.pdf'),
 'student': ('Marco Taboga, Multivariate Student t distribution', 'https://www.statlect.com/probability-distributions/multivariate-student-t-distribution'),
 'gamma': ('Marco Taboga, Gamma distribution', 'https://www.statlect.com/probability-distributions/gamma-distribution'),
 'chi2': ('Marco Taboga, Chi-square distribution', 'https://www.statlect.com/probability-distributions/chi-square-distribution'),
 'normal': ('Marco Taboga, Multivariate normal distribution', 'https://www.statlect.com/probability-distributions/multivariate-normal-distribution'),
 'accuracy': ('Hyndman and Athanasopoulos, Forecasting: Principles and Practice, 5.8', 'https://otexts.com/fpp3/accuracy.html'),
}

def fetch(item):
    key, (title, url) = item
    result = dict(key=key, title=title, requested_url=url)
    try:
        with urlopen(Request(url, headers={'User-Agent':'Mozilla/5.0'}), timeout=40) as r:
            data = r.read()
            result.update(status=r.status, final_url=r.url, content_type=r.headers.get('Content-Type'))
        is_pdf = data.startswith(b'%PDF')
        path = OUT/(key+('.pdf' if is_pdf else '.html'))
        path.write_bytes(data)
        result.update(file=str(path.relative_to(ROOT)), sha256=hashlib.sha256(data).hexdigest(),
                      bytes=len(data), kind='pdf' if is_pdf else 'html')
        if is_pdf:
            subprocess.run(['pdftotext','-layout',str(path),str(OUT/(key+'.txt'))], check=True)
        else:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(data, 'html.parser')
            for tag in soup(['script','style','nav']): tag.decompose()
            (OUT/(key+'.txt')).write_text(soup.get_text(' ',strip=True))
            result['anchors'] = sorted({t.get('id') for t in soup.find_all(id=True)})
    except Exception as e:
        result['error'] = str(e)
    return result

manifest_path=ROOT/'verification/external_manifest.json'
previous=json.loads(manifest_path.read_text())['sources'] if manifest_path.exists() else []
records=[r for r in previous if r['key'] in SOURCES and 'error' not in r
         and (ROOT/r['file']).exists()]
cached={r['key'] for r in records}
with ThreadPoolExecutor(max_workers=6) as pool:
    for future in as_completed([pool.submit(fetch,item) for item in SOURCES.items() if item[0] not in cached]):
        record=future.result();records.append(record)
        print(record['key'],record.get('status'),record.get('error','OK'),flush=True)
manifest=dict(accessed_utc=datetime.now(timezone.utc).isoformat(),
              sources=sorted(records,key=lambda r:r['key']))
(ROOT/'verification/external_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if any('error' in r for r in records):
    raise SystemExit('Some sources require repair; do not cite them as verified.')
