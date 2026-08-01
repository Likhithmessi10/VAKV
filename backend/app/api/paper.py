import uuid
import os
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from app.database.db import get_db
from app.database.models import Experiment, ExperimentRun, PaperDraft
from app.core.paper_generator import IEEEPaperGenerator

router = APIRouter(prefix="/api/paper", tags=["IEEE Paper Generator"])

class GeneratePaperRequest(BaseModel):
    experiment_id: str

@router.post("/generate")
async def generate_paper_draft(req: GeneratePaperRequest, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Experiment).where(Experiment.id == req.experiment_id))
    exp = result.scalars().first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    runs_res = await db.execute(select(ExperimentRun).where(ExperimentRun.experiment_id == exp.id))
    runs = runs_res.scalars().all()
    if not runs:
        raise HTTPException(status_code=400, detail="Experiment has no completed runs to generate paper from.")

    paper_data = IEEEPaperGenerator.generate_paper(exp, runs)

    paper_id = f"paper_{uuid.uuid4().hex[:8]}"
    draft = PaperDraft(
        id=paper_id,
        title=paper_data["title"],
        abstract=paper_data["abstract"],
        content_markdown=paper_data["markdown"],
        content_latex=paper_data["markdown"],
        experiment_ids_json=[exp.id],
        figures_json=paper_data["figures"],
        tables_json={}
    )
    db.add(draft)
    await db.commit()
    await db.refresh(draft)

    return {
        "paper_id": draft.id,
        "title": draft.title,
        "abstract": draft.abstract,
        "content_markdown": draft.content_markdown,
        "figures": draft.figures_json,
        "latex_path": paper_data["latex_path"],
        "docx_path": paper_data["docx_path"],
        "pdf_path": paper_data["pdf_path"],
        "csv_path": paper_data["csv_path"]
    }

@router.get("/download/{paper_id}/{fmt}")
async def download_paper_format(paper_id: str, fmt: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PaperDraft).where(PaperDraft.id == paper_id))
    draft = result.scalars().first()
    if not draft:
        raise HTTPException(status_code=404, detail="Paper draft not found")

    exp_id = draft.experiment_ids_json[0] if draft.experiment_ids_json else "default"
    static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "static_exports")

    if fmt in ["markdown", "md"]:
        return Response(content=draft.content_markdown, media_type="text/markdown", headers={"Content-Disposition": f"attachment; filename=IEEE_Paper_{paper_id}.md"})

    elif fmt in ["latex", "tex"]:
        tex_file = os.path.join(static_dir, f"ieee_paper_{exp_id}.tex")
        if os.path.exists(tex_file):
            return FileResponse(tex_file, filename=f"IEEE_Paper_{paper_id}.tex", media_type="application/x-tex")
        return Response(content=draft.content_markdown, media_type="text/plain")

    elif fmt in ["docx"]:
        docx_file = os.path.join(static_dir, f"ieee_paper_{exp_id}.docx")
        if os.path.exists(docx_file):
            return FileResponse(docx_file, filename=f"IEEE_Paper_{paper_id}.docx", media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        raise HTTPException(status_code=404, detail="DOCX file not found.")

    elif fmt in ["pdf"]:
        pdf_file = os.path.join(static_dir, f"ieee_paper_{exp_id}.pdf")
        if os.path.exists(pdf_file):
            return FileResponse(pdf_file, filename=f"IEEE_Paper_Draft_{paper_id}.pdf", media_type="application/pdf")
        return Response(content=draft.content_markdown, media_type="text/plain")

    elif fmt in ["csv"]:
        csv_file = os.path.join(static_dir, f"experiment_data_{exp_id}.csv")
        if os.path.exists(csv_file):
            return FileResponse(csv_file, filename=f"Empirical_Dataset_{exp_id}.csv", media_type="text/csv")
        raise HTTPException(status_code=404, detail="CSV dataset file not found.")

    elif fmt in ["bibtex", "bib"]:
        bib_content = """@article{vakv2026paper,
  title={VAKV: Adaptive Memory Virtualization Middleware for Long-Horizon LLM Agent Systems},
  author={AI Systems Research Group},
  journal={IEEE Transactions on Parallel and Distributed Systems (TPDS)},
  year={2026}
}"""
        return Response(content=bib_content, media_type="text/plain", headers={"Content-Disposition": f"attachment; filename=references_{paper_id}.bib"})

    else:
        raise HTTPException(status_code=400, detail="Unsupported export format.")
