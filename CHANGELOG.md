# Changelog

Mudanças relevantes por versão, no formato [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/).

## [Não lançado]

### Adicionado

- Instalação em um comando: `scripts/setup.sh` (Linux/macOS) e `scripts/setup.ps1` (Windows), com PyTorch em CPU
  ou CUDA.
- `scripts/baixar_modelo.py`: baixa os pesos da release e confere o SHA-256, sem precisar do `gh`.
- CI: testes, lint e instalação testada no Linux, no Windows e no macOS.
- `CITATION.cff`, `CONTRIBUTING.md`, `CHANGELOG.md`, `.editorconfig`, `.gitattributes`, `.python-version`.

### Alterado

- README: instalação pelos scripts, download dos pesos sem o `gh`, links para o VisioVia e para a monografia.

## [1.0.0]

Pesos usados no TCC e no [VisioVia Intelligence](https://github.com/JonathanMar/visiovia-intelligence).

[Não lançado]: https://github.com/JonathanMar/helmet-detect/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/JonathanMar/helmet-detect/releases/tag/v1.0.0
