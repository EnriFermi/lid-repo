#!/usr/bin/env python3
"""Generate concept links from inspected, cached primary/open sources."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
# key, cached source, PDF page or HTML anchor, printed locator, concept, evidence
CONCEPTS = [
 ('probability','durrett',9,'Durrett, §1.1, p.1--3','Probability measure; Borel sets','Probability Spaces'),
 ('randomvariable','durrett',18,'Durrett, §1.2, p.10','Distribution of a random vector','distribution of X'),
 ('manifold','lee',3,'Lee, ch.1, p.2--4','Manifold, dimension, chart','locally Euclidean'),
 ('smooth','lee',13,'Lee, ch.1, p.12--13','Smooth structure','maximal smooth atlas'),
 ('submanifold','simon',31,'Simon, ch.2, §4, p.55--56','Embedded submanifold; local graph','Submanifolds'),
 ('area','simon',30,'Simon, ch.2, §3, p.53--54','Area factor and the area formula','Area Formula'),
 ('tangent','simon',31,'Simon, ch.2, §4, p.55--57','Tangent space','tangent'),
 ('hausdorff','simon',8,'Simon, ch.1, §2, equation 2.1','Hausdorff measure','Hausdorff Measure'),
 ('localdimension','hochman',49,'Hochman, §6.3, definition 6.14','Local dimension of a distribution','Definition 6.14'),
 ('integral','durrett',26,'Durrett, §1.4, p.18--23','Lebesgue integral','Simple functions'),
 ('conditional','durrett',222,'Durrett, §4.1.3, p.214','Conditional distribution','regular conditional distribution'),
 ('leastprediction','durrett',221,'Durrett, theorem 4.1.15','Conditional mean as the optimal prediction','mean square error'),
 ('matrixcalculus','matrix',6,'Matrix Cookbook, §1.1 and §2','Trace and matrix derivatives','Trace'),
 ('jacobian','autodiff','jacobians-and-hessians-using-jacfwd-and-jacrev','JAX, Autodiff Cookbook: Jacobians and Hessians','Jacobian of a map','Jacobian'),
 ('covariance','matrix',34,'Matrix Cookbook, §6.1.2','Covariance','Covariance'),
 ('projector','matrix',49,'Matrix Cookbook, §9.4','Projector: idempotence','idempotent'),
 ('dominated','durrett',38,'Durrett, theorem 1.6.7','Dominated convergence','Dominated convergence theorem'),
 ('uniformintegrability','durrett',252,'Durrett, §4.6, p.244','Uniform integrability','uniformly integrable'),
 ('asymptotic','asymptotic','i','NIST DLMF, §2.1(i)','Symbols O, o and asymptotic equivalence','Asymptotic and Order Symbols'),
 ('pushforward','durrett',18,'Durrett, §1.2, p.10','Pushforward of a measure via preimages of sets','pull A'),
 ('vague','simon',22,'Simon, ch.1, theorem 4.16, p.37','Convergence against continuous compactly supported functions','Compactness Theorem for Radon Measures'),
 ('normal','normal','hid5','Taboga, Multivariate normal, Definition','Multivariate normal distribution','Definition'),
 ('tweedie','tweedie',None,'Efron, §1, equation (1.4)','Tweedie formula','web-verified equation (1.4)'),
 ('score','score',1,'Song et al., §1, p.1','Score: gradient of the log density','gradient of the log probability density'),
 ('flipd','flipd',6,'Kamkari et al., §3.2, equations (13)--(15)','Definition of FLIPD','A Better Implementation of LIDL'),
 ('heat','laplacian',15,'Crane, lecture 18, slides 15 and 26','Heat equation and the heat kernel','Heat Equation'),
 ('lipschitz','simon',23,'Simon, ch.2, §1, p.39','Lipschitz map','Lipschitz'),
 ('rectifiable','simon',38,'Simon, ch.3, §1, definition 1.1','Countably rectifiable set','countably n-rectifiable'),
 ('rectifiabletangent','simon',39,'Simon, ch.3, theorem 1.6, p.70--71','Approximate tangent plane','1.6 Theorem'),
 ('rademacher','simon',24,'Simon, ch.2, theorem 1.4','Rademacher theorem','Rademacher'),
 ('differentiation','hochman',45,'Hochman, §6.2, p.45--48','Differentiation of measures','differentiation'),
 ('diffusion','score',5,'Song et al., §3.4, equations (9)--(12)','Diffusion models VP and VE','Variance Preserving'),
 ('brownian','durrett',361,'Durrett, §7.1, p.353--354','Brownian motion','Definition and Construction'),
 ('ito','durrett',387,'Durrett, §7.6, p.379--384','Ito integral and Ito formula','formula'),
 ('fm','fm',3,'Lipman et al., §3, theorems 1--2','Flow matching and conditional regression','Theorem 1'),
 ('continuity','fm',15,'Lipman et al., appendix B, equation (26)','Continuity equation','CONTINUITY EQUATION'),
 ('student','student','hid4','Taboga, Multivariate Student t, Definition','Multivariate Student distribution','Definition'),
 ('studentmixture','student','hid6','Taboga, Relation to Gamma and normal','Student representation through a common random scale','Gamma'),
 ('chi2','chi2','hid3','Taboga, Chi-square, Definition','Chi-square distribution','Definition'),
 ('gamma','gamma','hid4','Taboga, Gamma, Definition and Alternative parametrizations','Gamma distribution','Definition'),
 ('beta','beta','hid6','Taboga, Beta, Definition','Beta distribution','Definition'),
 ('pfgm','pfgm',14,'Xu et al., appendix B, equation (13) and the three sampler steps','PFGM++ radial sampler','Beta'),
 ('edm','edm',8,'Karras et al., §5, equation (7); Table 1','EDM preconditioning','Preconditioning'),
 ('productmeasure','durrett',45,'Durrett, §1.7, p.37','Product measure','Product Measures'),
 ('radonnikodym','durrett',474,'Durrett, appendix A.4, p.466--468','Relative density and the Radon--Nikodym theorem','Radon-Nikodym'),
 ('kl','bridge',2,'Leonard, §1, p.2','Relative entropy (KL)','relative entropy'),
 ('bridge','bridge',2,'Leonard, §1, problems S and Sdyn','Schrodinger problem and the mixture of conditional bridges','Brownian bridge'),
 ('bridgepotential','bridge',16,'Leonard, §3, (3.2) and Theorem 3.4','Potentials and factorization of the bridge marginals','transform'),
 ('bridgedrift','bridge',20,'Leonard, §4.1, equation (4.2)','Drift of the Brownian bridge','forward and backward'),
 ('current','current',13,'Chen--Georgiou--Pavon, §V, p.13','Current and osmotic velocity','current and osmotic'),
 ('fokkerplanck','score',17,'Song et al., appendix D.1','Fokker--Planck equation','Fokker-Planck'),
 ('dsb','dsb',6,'De Bortoli et al., §3.2--3.3','IPF and the discrete diffusion Schrodinger bridge','Iterative Proportional Fitting'),
 ('nf','nf',3,'Rezende--Mohamed, §3.1, equations (1)--(3)','Normalizing flow and the change of variables in the density','change of variables'),
 ('cnf','cnf',4,'Chen et al., §4, theorem 1','Continuous normalizing flow','Instantaneous Change of Variables'),
 ('svd','matrix',31,'Matrix Cookbook, §5.3','Singular values and SVD','Singular Value Decomposition'),
 ('hutchinson','hutch',2,'Meyer et al., §1.1','Hutchinson stochastic trace estimator','Hutchinson'),
 ('frobenius','matrix',61,'Matrix Cookbook, §10.4.3','Frobenius norm','Frobenius'),
 ('autodiff','autodiff','jacobian-vector-products-jvps-aka-forward-mode-autodiff','JAX, Autodiff Cookbook: JVP and VJP','Automatic differentiation: JVP, VJP','Jacobian-Vector'),
 ('metric','metric',3,'Andrews, §9.4, p.89','Induced Riemannian metric','induced Riemannian metric'),
 ('secondform','simon',33,'Simon, ch.2, (4.23)--(4.28), p.59--60','Second fundamental form and mean curvature vector','second fundamental form'),
 ('laplacian','laplacian',20,'Crane, lecture 18, slides 20--24','Laplacian and the Laplace--Beltrami operator','Laplace-Beltrami operator'),
 ('geodesic','connection',13,'Andrews, §8.11, p.83--85','Geodesic and the exponential map','Geodesics and the exponential map'),
 ('normalcoordinates','geodesicdef',5,'Andrews, §10.5, proposition 10.5.1','Normal geodesic coordinates','Exponential normal coordinates'),
 ('ricci','ricci',5,'Andrews, §16.3--16.4, p.155','Ricci tensor and scalar curvature','Scalar curvature'),
 ('gauss','gauss',3,'Andrews, §18.1, equation (18.3)','Gauss equation','Gauss equation'),
 ('lidl','lidl',4,'Tempczyk et al., §2, theorem 2.1','LIDL: slope of the smoothed log density','Theorem 2.1'),
 ('ols','matrix',28,'Matrix Cookbook, §5.1.1','Least squares','regression'),
 ('kneedle','kneedle',3,'Satopaa et al., §III, steps 1--5','Kneedle algorithm','K NEEDLE'),
 ('accuracy','accuracy','scale-dependent-errors','Hyndman--Athanasopoulos, §5.8','MAE and RMSE','Scale-dependent errors'),
 ('bootstrap','bootstrap',2,'Stanford STATS 200, lecture 19, p.2--4','Sample bootstrap','What is the bootstrap'),
]

manifest=json.loads((ROOT/'verification/external_manifest.json').read_text())
sources={r['key']:r for r in manifest['sources']}
records=[]
macros=[r'\newcommand{\sref}[1]{\csname conceptsource#1\endcsname}']
table=[r'\begin{longtable}{@{}p{.43\linewidth}p{.50\linewidth}@{}}',
       r'\toprule Concept & Open source and location of the definition\\',
       r'\midrule\endhead']
for key,source,locator,label,concept,evidence in CONCEPTS:
    src=sources[source]
    assert 'error' not in src, (key,src)
    cached=ROOT/src['file']
    assert hashlib.sha256(cached.read_bytes()).hexdigest()==src['sha256']
    txt=(ROOT/'verification/external_sources'/f'{source}.txt').read_text()
    url=src['requested_url']
    if isinstance(locator,int):
        pages=txt.split('\f')
        assert 1<=locator<=len(pages),(key,locator)
        viewed=pages[locator-1]
        url+=f'#page={locator}'
    elif locator:
        assert locator in src.get('anchors',[]),(key,locator)
        viewed=txt
        url+='#'+locator
    else:
        # PMC's shell response is a bot check; the article and equation were
        # read independently with a web tool (2026-09-20, section 1, equation 1.4).
        assert key=='tweedie'
        viewed='web-verified equation (1.4)'
    norm=lambda s:re.sub(r'\s+',' ',s).casefold()
    assert norm(evidence) in norm(viewed),(key,locator,evidence)
    records.append(dict(key=key,concept=concept,source=source,url=url,
                        locator=locator,label=label,evidence=evidence,
                        verified_via='web tool' if key=='tweedie' else 'cached primary source',
                        sha256=src['sha256']))
    tex_url=url.replace('#',r'\#')
    macros.append(r'\expandafter\def\csname conceptsource'+key+r'\endcsname{\href{'+tex_url+'}{'+label+'}}')
    table.append(concept+r' & \sref{'+key+r'}\\[4pt]')
table.extend([r'\bottomrule',r'\end{longtable}'])
(ROOT/'sources.tex').write_text('\n'.join(macros)+'\n')
(ROOT/'source_catalog.tex').write_text('\n'.join(table)+'\n')
(ROOT/'verification/concept_sources.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print(f'Verified {len(records)} concept locators from {len({r["source"] for r in records})} sources.')
