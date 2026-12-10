<div align="center">

<img src="docs/assets/surround_title.png#gh-light-mode-only" width="320" alt="Surround">
<img src="docs/assets/surround_title_dark.png#gh-dark-mode-only" width="320" alt="Surround">

<h3>Camera-Controllable 360° Video Generation from Sparse Views via Persistent 3D Conditioning</h3>

<a href="https://facebookresearch.github.io/surround/assets/surround.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
<a href="https://facebookresearch.github.io/surround/"><img src="https://img.shields.io/badge/Project_Page-Surround-007ec6" alt="Project Page"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-FAIR_Noncommercial-80b918" alt="License: FAIR Noncommercial Research"></a>

<p>
  <a href="https://kvuong2711.github.io/">Khiem Vuong</a><sup><img src="docs/assets/affiliations/cmu.png" alt="Carnegie Mellon University" height="10"><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://nik-v9.github.io/">Nikhil Keetha</a><sup><img src="docs/assets/affiliations/cmu.png" alt="Carnegie Mellon University" height="10"><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://demuc.de/">Johannes Schönberger</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://scholar.google.com/citations?user=f-4YHeMAAAAJ">Lorenzo Bertoni</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://richardt.name/">Christian Richardt</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> <br>
  <a href="https://scholar.google.com/citations?user=484sccEAAAAJ">Samuel Rota Bulò</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://www.cs.cmu.edu/~deva/">Deva Ramanan</a><sup><img src="docs/assets/affiliations/cmu.png" alt="Carnegie Mellon University" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://www.cs.cmu.edu/~srinivas/">Srinivasa Narasimhan</a><sup><img src="docs/assets/affiliations/cmu.png" alt="Carnegie Mellon University" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://scholar.google.com/citations?user=CxbDDRMAAAAJ">Peter Kontschieder</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://phogzone.com/">Peter Hedman</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup>
</p>

<p><img src="docs/assets/affiliations/cmu.png" alt="Carnegie Mellon University" height="14"> Carnegie Mellon University &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <img src="docs/assets/affiliations/meta.svg" alt="Meta" height="14"> Meta Reality Labs</p>


</div>

---

## Updates

- **Code and model weights are under final legal review and will be released very soon.**

## Overview

From one or more perspective images, **Surround** generates camera-controllable
360° video of the scene, by fine-tuning a video diffusion model conditioned on
panoramic point-cloud renders for geometry/camera and on the input images for
appearance.

---

## License

The majority of Surround is licensed under the FAIR Noncommercial Research
License, however portions of the project are available under separate license
terms: three.js and Spark, used by the project website, are licensed under the
MIT license. See [LICENSE](LICENSE).

## Citation

```bibtex
@misc{vuong2026surround,
  title  = {{Surround}: Camera-Controllable 360° Video Generation
            from Sparse Views via Persistent {3D} Conditioning},
  author = {Vuong, Khiem and Keetha, Nikhil and Sch{\"o}nberger, Johannes
            and Bertoni, Lorenzo and Richardt, Christian and Rota Bul{\`o}, Samuel
            and Ramanan, Deva and Narasimhan, Srinivasa
            and Kontschieder, Peter and Hedman, Peter},
  year   = {2026}
}
```
