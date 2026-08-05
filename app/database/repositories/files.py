"""File metadata repository."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import AnalysisJob, ProjectFile


class FileRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_file(
        self,
        file_id: str,
        filename: str,
        content_type: str,
        path: str,
        size_bytes: int,
    ) -> ProjectFile:
        row = ProjectFile(
            id=file_id,
            filename=filename,
            content_type=content_type,
            path=path,
            size_bytes=size_bytes,
        )
        self.session.add(row)
        await self.session.commit()
        await self.session.refresh(row)
        return row

    async def get_file(self, file_id: str) -> ProjectFile | None:
        result = await self.session.execute(select(ProjectFile).where(ProjectFile.id == file_id))
        return result.scalar_one_or_none()

    async def create_job(
        self, job_id: str, file_id: str, requirements: str = ""
    ) -> AnalysisJob:
        job = AnalysisJob(id=job_id, file_id=file_id, status="pending", requirements=requirements)
        self.session.add(job)
        await self.session.commit()
        await self.session.refresh(job)
        return job

    async def update_job(
        self, job_id: str, status: str, result_json: dict | None = None
    ) -> AnalysisJob | None:
        result = await self.session.execute(select(AnalysisJob).where(AnalysisJob.id == job_id))
        job = result.scalar_one_or_none()
        if job is None:
            return None
        job.status = status
        if result_json is not None:
            job.result_json = result_json
        await self.session.commit()
        await self.session.refresh(job)
        return job
