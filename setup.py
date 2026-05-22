from setuptools import setup, find_packages

setup(
    name="ehi-umls",
    version="1.0.0",
    description="Entity Hallucination Index with UMLS-based Domain Adaptation",
    author="Praveen Kumar Katwe",
    author_email="katweNLP@github.com",
    url="https://github.com/katweNLP/EHI-UMLS",
    py_modules=["ehi_umls", "umls_linker"],
    install_requires=[
        "scispacy>=0.5.4",
        "spacy>=3.5",
        "numpy>=1.24",
        "pandas>=1.5",
    ],
    extras_require={
        "demo": ["streamlit>=1.28"],
    },
    python_requires=">=3.9",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
)
