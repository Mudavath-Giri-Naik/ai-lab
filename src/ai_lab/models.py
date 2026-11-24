from pydantic import BaseModel, EmailStr, Field, field_validator


class Ticket(BaseModel):
    id: int
    email: EmailStr
    priority: int = Field(ge=1, le=5)
    tags: list[str]

    @field_validator('tags')
    @classmethod
    def check_tags(cls, values: list[str]) -> list[str]:
        if any(not v.strip() for v in values):
            raise ValueError('Tags cannot be blank')
        return [v.strip() for v in values]
