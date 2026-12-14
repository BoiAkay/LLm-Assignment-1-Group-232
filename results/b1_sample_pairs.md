**Sample 1** (aws_04, pages 980-982, grounding overlap 0.722)

Instruction: Can you guide me on how to increase the number of active vCPUs from 8 to 16 on an m6i.4xlarge instance?

Response:
1. Open a PowerShell window.
2. Type `Edit-EC2InstanceCpuOption -InstanceId 'i-1234567890abcdef0' -CoreCount 8 -ThreadsPerCore 2`.
3. Press Enter to execute the command.
4. Verify the change by running `aws ec2 describe-instances`.

---
**Sample 2** (aws_01, pages 198-201, grounding overlap 1.0)

Instruction: Can I reopen a recommendation for all accounts in my AWS organization?

Response:
1. Sign in to the Trusted Advisor console at https://console.aws.amazon.com/trustedadvisor/home/.
2. On the Trusted Advisor Priority page, make sure that you're on the My Organization tab.
3. Under Closed recommendations, select a recommendation that was Dismissed, and then choose Reopen.
4. In the Reopen recommendation dialog box, describe why you're reopening the recommendation.
5. Choose Reopen. The recommendation status changes to In progress and appears under the Active tab.
6. Follow the steps in the recommendation details.

---
**Sample 3** (aws_01, pages 81-84, grounding overlap 1.0)

Instruction: I'm having trouble reopening a resolved case. Can you guide me through the process?

Response:
1. Sign in to the AWS Support Center Console.
2. Choose View all cases and then choose the Subject or the Case ID of the support case that you want to reopen.
3. Choose Reopen case.
4. Under Correspondence, for Reply, enter the case details.
5. (Optional) Choose Choose files to attach files to your case. You can attach up to 3 files.
6. For Contact methods, choose one of the following options:
   - Web – Get notified by email and the Support Center.
   - Chat – Chat online with a support agent.
   - Phone – Receive a phone call from a support agent.
7. (Optional) For Additional contacts, enter email addresses for other people that you want to receive case correspondences.
8. Review your case details and choose Submit.

---
**Sample 4** (aws_04, pages 1496-1498, grounding overlap 0.706)

Instruction: How can I set the default launch template version using the AWS CLI?

Response:
1. Open a terminal window.
2. Run the following command to set the default version to 2.
   ```
   aws ec2 modify-launch-template \
       --launch-template-id lt-0abcd290751193123 \
       --default-version 2
   ```
3. Confirm the change by listing the launch template versions.

---
**Sample 5** (aws_02, pages 37-40, grounding overlap 0.722)

Instruction: Why am I seeing a NO_PATH when trying to reach a resource in another VPC?

Response:
1. Confirm that the source and destination VPCs are connected by a supported resource, like a peering connection.
2. Check if the source VPC has a route to the destination VPC's CIDR block.
3. Verify that the destination VPC has a route to the source VPC's CIDR block.
4. Ensure that the VPCs are in the same region.
