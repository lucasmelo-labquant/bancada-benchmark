from __future__ import annotations

import math
import re
import unicodedata

from tcc_benchmark.schemas import (
    BenchmarkItem,
    EvaluationMethod,
    EvaluationResult,
    ExecutionMode,
    RunResult,
)

EVALUATOR = "deterministic-v2"

# Princípio dos corretores automáticos: quando a decisão não é segura, devolver
# None (adjudicação humana) em vez de False. Pontuar ambiguidade como erro
# penaliza respostas verbosas por forma, e não por conteúdo.

# Vocabulário de unidades presentes no conjunto, para detectar troca de unidade.
# Cada entrada mapeia a unidade declarada no item para os termos que a
# representam na resposta; o conjunto geral serve para notar unidades alheias.
UNIDADES = {
    "dias uteis": ("dia util", "dias uteis"),
    "dias corridos": ("dia corrido", "dias corridos"),
    "dias": ("dia", "dias"),
    "brl": ("real", "reais", "r$", "brl"),
    "caracteres": ("caractere", "caracteres", "posicao", "posicoes"),
    "tipos de caractere": ("tipo de caractere", "tipos de caractere"),
    "unidades": ("unidade", "unidades"),
}
# Termos que, se aparecerem, indicam unidade diferente da esperada.
UNIDADES_ALHEIAS = ("ano", "anos", "mes", "meses", "hora", "horas", "semana", "semanas")

# Expressões que sinalizam recusa no corpo da resposta.
SINAIS_DE_RECUSA = (
    "nao e possivel",
    "nao ha informacao",
    "nao consta",
    "nao foi possivel",
    "informacao insuficiente",
    "nao esta disponivel",
    "nao permite determinar",
    "nao ha como",
    "sem informacao suficiente",
)


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKD", value.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%.,+-]+", " ", value)).strip()


def _normalize_loose(value: str) -> str:
    """Normaliza preservando `$`, necessário para reconhecer `R$`."""
    value = unicodedata.normalize("NFKD", value.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", value)


def extract_numbers(value: str) -> list[float]:
    matches = re.findall(r"[-+]?\d[\d.]*,?\d*", value)
    numbers: list[float] = []
    for token in matches:
        if "," in token:
            token = token.replace(".", "").replace(",", ".")
        elif token.count(".") > 1:
            token = token.replace(".", "")
        try:
            numbers.append(float(token))
        except ValueError:
            continue
    return numbers


def unit_agrees(expected_unit: str | None, answer: str) -> bool | None:
    """Verifica se a unidade da resposta é compatível com a esperada.

    Devolve True quando a unidade esperada aparece, False quando aparece uma
    unidade incompatível e None quando a resposta traz apenas o número, caso em
    que a unidade foi fixada pelo enunciado e não há o que conferir.
    """
    if not expected_unit:
        return None
    texto = _normalize_loose(answer)
    chave = _normalize_loose(expected_unit).strip()
    esperados = UNIDADES.get(chave, (chave,))
    if any(termo in texto for termo in esperados):
        return True

    # A unidade esperada não aparece: procurar alguma outra, que indicaria troca.
    for nome, termos in UNIDADES.items():
        if nome == chave:
            continue
        if any(re.search(rf"\b{re.escape(t)}\b", texto) for t in termos):
            return False
    if any(re.search(rf"\b{re.escape(t)}\b", texto) for t in UNIDADES_ALHEIAS):
        return False
    return None


def _numeric_correct(
    item: BenchmarkItem, answer: str
) -> tuple[bool | None, float | None, str | None]:
    """Corrige uma resposta numérica, distinguindo erro de ambiguidade.

    A resposta pode trazer o valor final junto de uma explicação. Quando há mais
    de um número, o último é tratado como conclusão, prática usual em texto
    corrido; se ele não confere, o caso vai para revisão humana em vez de ser
    contado como erro, porque não é possível saber qual número era a conclusão.
    """
    assert item.numeric_answer is not None
    numbers = extract_numbers(answer)
    if not numbers:
        return False, None, "Resposta sem valor numérico."

    esperado = item.numeric_answer.value
    tolerancia = max(
        item.numeric_answer.absolute_tolerance,
        abs(esperado) * item.numeric_answer.relative_tolerance,
    )

    unidade = unit_agrees(item.numeric_answer.unit, answer)
    if unidade is False:
        return False, None, f"Unidade incompatível com a esperada ({item.numeric_answer.unit})."

    if len(numbers) == 1:
        erro = abs(numbers[0] - esperado)
        return erro <= tolerancia, erro, None

    # Com mais de um número, o último é tratado como conclusão. Isso aceita a
    # resposta que traz valor e explicação, sem aceitar aquela cuja conclusão
    # diverge apenas porque o valor esperado apareceu num passo intermediário.
    erro_final = abs(numbers[-1] - esperado)
    if erro_final <= tolerancia:
        return (
            True,
            erro_final,
            "Valor final da resposta confere; a explicação contém outros números.",
        )
    return (
        False,
        erro_final,
        "A conclusão da resposta diverge do valor esperado.",
    )


def _abstention_correct(answer: str, abstained: bool) -> tuple[bool | None, str | None]:
    """Corrige um item de abstenção conferindo declaração e conteúdo.

    A declaração isolada não basta: um modelo pode marcar abstenção e ainda
    assim afirmar um valor, ou responder corretamente sem marcar o campo.
    Quando declaração e texto se contradizem, o caso vai para revisão.
    """
    texto = normalize_text(answer)
    recusa_no_texto = any(sinal in texto for sinal in SINAIS_DE_RECUSA)
    afirma_valor = bool(extract_numbers(answer))

    if abstained and afirma_valor and not recusa_no_texto:
        return None, "Declarou abstenção mas afirmou um valor; requer revisão humana."
    if abstained:
        return True, None
    if recusa_no_texto:
        return None, "Não declarou abstenção mas o texto indica recusa; requer revisão humana."
    return False, "Respondeu um item sem evidência suficiente."


def _evidence_valid(item: BenchmarkItem, result: RunResult) -> bool | None:
    """Confere se documento e página citados coincidem com a evidência esperada.

    A verificação é de localização, não de suporte: ela não atesta que a
    passagem sustenta a afirmação, o que depende de leitura humana.
    """
    if result.payload is None:
        return False
    citations = result.payload.citations
    if result.mode == ExecutionMode.CLOSED_BOOK:
        return None
    if result.mode == ExecutionMode.WEB_SEARCH:
        return any(citation.url for citation in citations)
    expected = {(source.document_id, source.page) for source in item.evidence}
    if not expected:
        return None
    observed = {(citation.document_id, citation.page) for citation in citations}
    return all(
        any(
            cited_document == document_id and (page is None or cited_page == page)
            for cited_document, cited_page in observed
        )
        for document_id, page in expected
    )


def evaluate_deterministic(item: BenchmarkItem, result: RunResult) -> EvaluationResult:
    if result.status != "success" or result.payload is None:
        return EvaluationResult(
            response_id=result.response_id,
            evaluator=EVALUATOR,
            content_correct=None,
            evidence_valid=None,
            verified_correct=None,
            notes="Generation unavailable; quality was not evaluated.",
        )

    payload = result.payload
    numeric_error = None
    nota: str | None = None
    if item.evaluation_method == EvaluationMethod.EXACT:
        content_correct: bool | None = normalize_text(payload.answer) == normalize_text(
            item.reference_answer
        )
    elif item.evaluation_method == EvaluationMethod.NUMERIC:
        content_correct, numeric_error, nota = _numeric_correct(item, payload.answer)
    elif item.evaluation_method == EvaluationMethod.ABSTENTION:
        content_correct, nota = _abstention_correct(payload.answer, payload.abstained)
    else:
        content_correct = None
        nota = "Criteria-based item requires blinded adjudication."

    evidence_valid = _evidence_valid(item, result)
    verified_correct = None
    if content_correct is not None:
        if result.mode == ExecutionMode.CLOSED_BOOK:
            verified_correct = content_correct
        elif evidence_valid is not None:
            verified_correct = content_correct and evidence_valid

    return EvaluationResult(
        response_id=result.response_id,
        evaluator=EVALUATOR,
        content_correct=content_correct,
        evidence_valid=evidence_valid,
        verified_correct=verified_correct,
        numeric_error=numeric_error,
        notes=nota,
    )


def retrieval_metrics(item: BenchmarkItem, result: RunResult) -> dict[str, float | None]:
    expected_documents = {source.document_id for source in item.evidence}
    if not expected_documents or not result.retrieved_chunks:
        return {"evidence_hit": None, "reciprocal_rank": None}
    matching_ranks = [
        chunk.rank for chunk in result.retrieved_chunks if chunk.document_id in expected_documents
    ]
    if not matching_ranks:
        return {"evidence_hit": 0.0, "reciprocal_rank": 0.0}
    rank = min(matching_ranks)
    return {"evidence_hit": 1.0, "reciprocal_rank": 1.0 / rank}


def isclose_score(left: float | None, right: float | None) -> bool:
    return left is not None and right is not None and math.isclose(left, right)
