from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Input schema for POST /predict containing ALLOWED FEATURES only."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    call_failure: int = Field(..., alias="Call Failure", ge=0)
    complains: int = Field(..., alias="Complains", ge=0, le=1)
    subscription_length: int = Field(..., alias="Subscription Length", ge=0)
    charge_amount: int = Field(..., alias="Charge Amount", ge=0, le=9)
    seconds_of_use: int = Field(..., alias="Seconds of Use", ge=0)
    frequency_of_use: int = Field(..., alias="Frequency of use", ge=0)
    frequency_of_sms: int = Field(..., alias="Frequency of SMS", ge=0)
    distinct_called_numbers: int = Field(..., alias="Distinct Called Numbers", ge=0)
    age_group: int = Field(..., alias="Age Group", ge=1, le=5)
    tariff_plan: int = Field(..., alias="Tariff Plan", ge=1, le=2)
    status: int = Field(..., alias="Status", ge=1, le=2)
    age: int = Field(..., alias="Age", ge=0)


class PredictResponse(BaseModel):
    """Response schema for POST /predict."""

    label: int | str
    positive_probability: float = Field(..., ge=0.0, le=1.0)
    model_version: str
