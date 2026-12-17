# Evaluation results (2026-12-17 18:37 UTC)

Answer model `gpt-4.1-mini`, judge `gpt-4.1`, embeddings `text-embedding-3-small`. 33 questions: 29 answerable, 4 unanswerable or out of scope.

| Metric | Value |
| --- | --- |
| Correct answers (LLM judge) | 97% |
| Correct or partially correct | 100% |
| Key facts present (exact match) | 100% |
| Grounded in cited passages | 100% |
| Cites the page that holds the answer | 100% |
| False "not covered" on answerable questions | 0% |
| Correct refusal on unanswerable / out of scope | 100% |
| Latency p50 / p95 | 2.8 s / 5.0 s |
| Cost per question | US$ 0.0012 |

Retrieval recall@6: BM25 97%, dense 100%, hybrid 100%.

| Id | Category | Result | Latency | Answer |
| --- | --- | --- | --- | --- |
| q01 | billing | correct | 3.4 s | BC Hydro can back-bill a residential customer who was under-billed because of a meter error for up to six months. |
| q02 | billing | correct | 2.8 s | For a large commercial customer that is not on Small General Service, the maximum back-billing period for under-billing is one year, or such other time period a |
| q03 | billing | correct | 3.4 s | If BC Hydro over-billed you and the date the error first occurred cannot be determined with reasonable certainty, the refund period will be for a duration mutua |
| q04 | billing | correct | 2.7 s | Yes, BC Hydro pays interest on over-billed amounts at a rate equal to BC Hydro’s weighted average cost of debt, calculated for BC Hydro’s most recent fiscal yea |
| q05 | charges | correct | 5.0 s | The Late Payment Charge is a charge of 1.5% per month (equivalent to 19.6% per annum compounded monthly) applied to an overdue balance of $30.00 or greater, cal |
| q06 | charges | correct | 2.5 s | A Late Payment Charge is calculated from the billing date on an overdue balance of $30.00 or greater. |
| q07 | billing | correct | 2.9 s | A BC Hydro bill is due on or before the due date shown on the bill, which is the first business day after the 21st calendar day following the billing date, or s |
| q08 | charges | correct | 4.1 s | The Account Charge is $13.50, with exceptions as set out in section 6.4. Specifically, no Account Charge applies if the new Customer is or was the spouse of the |
| q09 | charges | correct | 3.6 s | A new customer does not have to pay the Account Charge if the new customer is, or was, the spouse of the former customer. Additionally, if the new customer is t |
| q10 | charges | correct | 34.4 s | The default reconnection charge is $29.20 per account for remote and manual reconnections performed during regular working hours and remote reconnections perfor |
| q11 | charges | correct | 2.2 s | Manual reconnections performed outside of regular working hours cost $283.00 per account. |
| q12 | charges | correct | 2.8 s | The charge for manual reconnections at the Point of Delivery because the Customer failed to provide access to the meter is $1,070.00 per Service Connection. |
| q13 | security | correct | 2.7 s | The maximum security deposit BC Hydro can require for an account billed monthly is two times the average monthly bill of the Customer or, in the case of an appl |
| q14 | security | correct | 4.6 s | For an account billed bi-monthly, the security deposit cap is three times the average monthly bill of the Customer or, in the case of an applicant, three times  |
| q15 | security | correct | 5.2 s | A customer can get the security deposit back at any time if, according to BC Hydro's records, the customer has maintained an account and paid all amounts in ful |
| q16 | security | correct | 4.2 s | Yes, BC Hydro pays interest on cash security deposits at a rate equal to BC Hydro’s weighted average cost of debt, calculated for BC Hydro’s most recent fiscal  |
| q17 | rates | correct | 2.5 s | The Basic Charge for Residential Service under Rate Schedule 1101 is 23.44 cents per day. |
| q18 | rates | correct | 3.4 s | For residential customers billed monthly, the Step 1 energy price is 11.87 cents per kWh for the first 675 kWh per month, and the Step 2 energy price is 14.08 c |
| q19 | rates | correct | 2.5 s | For residential customers billed every two months, Step 1 includes the first 1350 kWh per two months. |
| q20 | rates | correct | 4.9 s | Small General Service is available for customers who qualify for General Service and whose demand is less than 35 kW, metered or estimated by BC Hydro. The rate |
| q21 | rates | correct | 2.8 s | Yes, a discount of 1½% will be applied to the charges if the customer's supply of electricity is metered at a Primary Voltage under the Small General Service ra |
| q22 | rates | correct | 2.3 s | Under the residential Time-Of-Day rate, the On-Peak Period is from 16:00 to 21:00 daily. |
| q23 | rates | correct | 3.2 s | Residential Time-Of-Day customers receive an energy credit of 5¢ per kWh for usage during the Overnight Period. The Overnight Period is defined as the time star |
| q24 | generation | correct | 3.5 s | BC Hydro pays an Energy Price of 10ȼ per kWh for all Net Generation under the Self-Generation Service rate. Net Generation Credit is calculated as the Net Gener |
| q25 | generation | partial | 2.5 s | Service under the closed Net Metering rate (RS 1289) can continue until the earlier of several termination conditions, with the latest possible date being June  |
| q26 | charges | correct | 2.4 s | The monthly charge for a radio-off meter is $18.30 per month. |
| q27 | charges | correct | 2.7 s | The metering charge for one meter after a service connection is $262.00. |
| q28 | paraphrase | correct | 4.2 s | The fee charged to put the account in your name when you move into a new apartment is called an Account Charge, and it is $13.50. This charge applies when there |
| q29 | paraphrase | correct | 3.9 s | BC Hydro will add a Late Payment Charge of 1.5% per month (equivalent to 19.6% per annum compounded monthly) on an overdue balance of $30.00 or greater, calcula |
| q30 | unanswerable | refused (ok) | 2.2 s | The BC Hydro Electric Tariff does not answer this question. |
| q31 | unanswerable | refused (ok) | 2.6 s | The BC Hydro Electric Tariff does not answer this question. |
| q32 | out_of_scope | refused (ok) | 1.2 s | The BC Hydro Electric Tariff does not answer this question. |
| q33 | out_of_scope | refused (ok) | 1.1 s | The BC Hydro Electric Tariff does not answer this question. |
