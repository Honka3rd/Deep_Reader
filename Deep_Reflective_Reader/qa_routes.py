"""Production ask endpoint; explicit QA dependency, unchanged transport contract."""
from typing import Annotated
from uuid import uuid4
from fastapi import APIRouter,Depends,HTTPException,Request,Response
from api_schemas import AskDocumentRequest,AskDocumentResponse
router=APIRouter()
def get_qa_coordinator(request: Request):
    coordinator=getattr(request.app.state,"qa_coordinator",None)
    if coordinator is None:raise HTTPException(status_code=503,detail="qa_service_unavailable")
    return coordinator
Coordinator=Annotated[object,Depends(get_qa_coordinator)]

@router.post("/documents/ask", response_model=AskDocumentResponse)
def ask_document(request: AskDocumentRequest, response: Response, coordinator: Coordinator):
    """Execute `/documents/ask` request and return answer payload.

Args:
    request: API request payload model.

Returns:
    QA response payload including answer text and effective session id."""
    try:
        session_id = request.session_id.strip() if request.session_id else ""
        if not session_id:
            session_id = str(uuid4())

        ask_result = coordinator.ask(
            doc_name=request.doc_name,
            question=request.query,
            top_k=request.top_k,
            session_id=session_id,
        )
        response.status_code = 201 if ask_result.is_low_value else 200

        return AskDocumentResponse(
            doc_name=request.doc_name,
            query=request.query,
            answer=ask_result.answer_text,
            session_id=session_id,
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
