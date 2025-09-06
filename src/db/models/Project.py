import sqlalchemy as sa
from sqlalchemy.orm import relationship
from sqlalchemy.orm import mapped_column, Mapped
from typing import List
from .Task import Task
from .base import Base

class Project(Base):
    __tablename__ = 'projects'

    id : Mapped[int] = mapped_column(primary_key=True, comment='Unique identifier for each project')
    name : Mapped[str] = mapped_column(comment='Name of the project in the CVAT')
    updated_date : Mapped[sa.DateTime] = mapped_column(comment='The date the project was last updated in CVAT')

    tasks : Mapped[List["Task"]] = relationship(back_populates="project")
